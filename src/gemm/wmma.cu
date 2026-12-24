#include "cuops/kernels.hpp"
#include "cuops/ops/linear.h"
#include "cuops/linear_shape.hpp"
#include "cuops/primitives/async_copy.cuh"
#include "cuda_check.cuh"
#include <mma.h>
#include <algorithm>
#include <cstdint>

namespace cuops::tf {
namespace linear_detail {

namespace wmma = nvcuda::wmma;

__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.f + tanhf(0.79788456f * x * (1.f + 0.044715f * x * x)));
}

// Four warps form a 2x2 grid of 32x32 output tiles. Each warp keeps four
// 16x16 accumulator fragments, reusing each input fragment twice.
template<bool Async, bool BiasGelu>
__global__ void projection(const half* x, const half* w, const half* bias, half* y,
                           int m, int n, int k) {
    __shared__ __align__(32) half sx[2][tile * pitch], sw[2][tile * pitch];
    __shared__ __align__(32) float scratch[threads / 32][16 * 16];
    const int row0 = blockIdx.y * tile, col0 = blockIdx.x * tile;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wr = (warp / 2) * 32, wc = (warp % 2) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);

    stage_panel<Async>(sx[0], x, m, k, row0, 0);
    stage_panel<Async>(sw[0], w, n, k, col0, 0);
    if constexpr (Async) __pipeline_commit();
    const int panels = 1 + (k - 1) / depth;
    for (int p = 0; p < panels; ++p) {
        // Wait for each thread's copies, then publish to *all* warps. This
        // barrier also protects reuse of the previous panel's shared storage.
        if constexpr (Async) __pipeline_wait_prior(0);
        __syncthreads();
        const int stage = p % 2;
        if (p + 1 < panels) {
            const int next = stage ^ 1;
            stage_panel<Async>(sx[next], x, m, k, row0, (p + 1) * depth);
            stage_panel<Async>(sw[next], w, n, k, col0, (p + 1) * depth);
            if constexpr (Async) __pipeline_commit();
        }

        #pragma unroll
        for (int t = 0; t < depth; t += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                wmma::load_matrix_sync(a[i], sx[stage] + (wr + i * 16) * pitch + t, pitch);
                // Reading row-major [N,K] as column-major [K,N] transposes W.
                wmma::load_matrix_sync(b[i], sw[stage] + (wc + i * 16) * pitch + t, pitch);
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
    }

    // WMMA fragment-to-lane mapping is opaque. Convert one fragment at a time
    // to row-major shared storage before applying a per-column bias or masks.
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(scratch[warp], acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int e = lane; e < 256; e += 32) {
                const int r = row0 + wr + i * 16 + e / 16;
                const int c = col0 + wc + j * 16 + e % 16;
                if (r < m && c < n) {
                    float v = scratch[warp][e];
                    if constexpr (BiasGelu) v = gelu_tanh(v + __half2float(bias[c]));
                    y[std::size_t(r) * n + c] = __float2half_rn(v);
                }
            }
            __syncwarp();
        }
    }
}

template<bool BiasGelu>
inline void launch(const half* x, const half* weight, const half* bias, half* y,
                   int m, int n, int k, cudaStream_t stream, bool use_async) {
    validate(x, weight, y, m, n, k, n);
    if (BiasGelu && (!bias || bias == y))
        throw std::invalid_argument("fused projection requires a separate bias");
    if (m > 65535 * tile) throw std::invalid_argument("WMMA grid exceeds y limit");
    const dim3 grid(1 + (n - 1) / tile, 1 + (m - 1) / tile);
    const bool aligned = k % 8 == 0 && reinterpret_cast<std::uintptr_t>(x) % 16 == 0 &&
                         reinterpret_cast<std::uintptr_t>(weight) % 16 == 0;
    if (use_async && aligned)
        projection<true, BiasGelu><<<grid, threads, 0, stream>>>(x, weight, bias, y, m, n, k);
    else
        projection<false, BiasGelu><<<grid, threads, 0, stream>>>(x, weight, bias, y, m, n, k);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void bias_gelu_kernel(half* y, const half* bias, std::size_t count, int n) {
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += std::size_t(gridDim.x) * blockDim.x)
        y[i] = __float2half_rn(gelu_tanh(__half2float(y[i]) + __half2float(bias[i % n])));
}

}  // namespace linear_detail

void linear_wmma(const half* x, const half* weight, half* y,
                 int m, int n, int k, cudaStream_t stream, bool use_async) {
    linear_detail::launch<false>(x, weight, nullptr, y, m, n, k, stream, use_async);
}

void linear_bias_gelu_wmma(const half* x, const half* weight, const half* bias, half* y,
                           int m, int n, int k, cudaStream_t stream) {
    linear_detail::launch<true>(x, weight, bias, y, m, n, k, stream, true);
}

void bias_gelu_inplace(half* y, const half* bias, int m, int n, cudaStream_t stream) {
    if (!y || !bias || y == bias || m <= 0 || n <= 0)
        throw std::invalid_argument("bias_gelu requires Y[M,N] and bias[N]");
    const auto count = std::size_t(m) * n;
    const int blocks = static_cast<int>(std::min<std::size_t>(1 + (count - 1) / kernels::elementwise_threads, 65535));
    linear_detail::bias_gelu_kernel<<<blocks, kernels::elementwise_threads, 0, stream>>>(y, bias, count, n);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuops::tf
