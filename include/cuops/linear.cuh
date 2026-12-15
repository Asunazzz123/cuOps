#pragma once

#include "cuops/linear_ref.hpp"
#include "cuda_check.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <mma.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <type_traits>

namespace cuops::tf {

inline void check_cublas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + " failed with cuBLAS status " +
                                 std::to_string(static_cast<int>(status)));
}

// Contiguous X[M,K], W[N,K]. Output Y[M,N] may be a column slice of a packed
// tensor. The caller owns the handle, uses host scalars, and serializes access.
// Changing its stream also resets any custom cuBLAS workspace.
template<class T>
inline void linear(cublasHandle_t handle, const T* x, const T* weight, T* y,
                   int m, int n, int k, cudaStream_t stream, int output_stride = 0) {
    static_assert(std::is_same_v<T, half> || std::is_same_v<T, __nv_bfloat16> ||
                  std::is_same_v<T, float>, "linear supports FP16, BF16 or FP32");
    const int stride = output_stride == 0 ? n : output_stride;
    linear_detail::validate(x, weight, y, m, n, k, stride);
    if (!handle) throw std::invalid_argument("linear needs a cuBLAS handle");
    cublasPointerMode_t mode;
    check_cublas(cublasGetPointerMode(handle, &mode), "cublasGetPointerMode");
    if (mode != CUBLAS_POINTER_MODE_HOST)
        throw std::invalid_argument("linear requires cuBLAS host pointer mode");
    cudaStream_t current;
    check_cublas(cublasGetStream(handle, &current), "cublasGetStream");
    if (current != stream)
        check_cublas(cublasSetStream(handle, stream), "cublasSetStream");

    constexpr auto dtype = std::is_same_v<T, float> ? CUDA_R_32F :
                           std::is_same_v<T, half> ? CUDA_R_16F : CUDA_R_16BF;
    constexpr auto compute = std::is_same_v<T, float> ? CUBLAS_COMPUTE_32F_PEDANTIC :
                                                       CUBLAS_COMPUTE_32F;
    // cuBLAS sees column-major W^T and X^T. Compute Y^T = (W^T)^T X^T.
    constexpr float alpha = 1, beta = 0;
    check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
                              &alpha, weight, dtype, k, x, dtype, k, &beta,
                              y, dtype, stride, compute, CUBLAS_GEMM_DEFAULT),
                 "cublasGemmEx");
}

namespace linear_detail {

namespace wmma = nvcuda::wmma;
constexpr int tile = 64, depth = 32, threads = 128;
constexpr int pitch = depth + 8;  // skew rows by four shared-memory banks

// A 64x32 panel per operand. Fast path requires 16-byte aligned rows, making
// each 8-element chunk either fully valid or fully padded. Otherwise support
// arbitrary strides and K tails with ordinary scalar copies.
template<bool Async>
__device__ __forceinline__ void stage_panel(half* dst, const half* src, int rows, int k,
                                            int row0, int k0) {
    constexpr int width = Async ? 8 : 1;
    #pragma unroll
    for (int i = 0; i < tile * depth; i += threads * width) {
        const int elem = i + threadIdx.x * width;
        const int r = elem / depth, c = elem % depth;
        const int row = row0 + r, col = k0 + c;
        const bool valid = row < rows && col < k;
        half* out = dst + r * pitch + c;
        const half* in = valid ? src + std::size_t(row) * k + col : src;
        if constexpr (Async) {
            __pipeline_memcpy_async(out, in, 16, valid ? 0 : 16);
        } else {
            *out = valid ? *in : __float2half(0.f);
        }
    }
}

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

inline void linear_wmma(const half* x, const half* weight, half* y,
                        int m, int n, int k, cudaStream_t stream, bool use_async = true) {
    linear_detail::launch<false>(x, weight, nullptr, y, m, n, k, stream, use_async);
}

inline void linear_bias_gelu_wmma(const half* x, const half* weight, const half* bias, half* y,
                                  int m, int n, int k, cudaStream_t stream) {
    linear_detail::launch<true>(x, weight, bias, y, m, n, k, stream, true);
}

inline void bias_gelu_inplace(half* y, const half* bias, int m, int n, cudaStream_t stream) {
    if (!y || !bias || y == bias || m <= 0 || n <= 0)
        throw std::invalid_argument("bias_gelu requires Y[M,N] and bias[N]");
    const auto count = std::size_t(m) * n;
    const int blocks = static_cast<int>(std::min<std::size_t>((count + 255) / 256, 65535));
    linear_detail::bias_gelu_kernel<<<blocks, 256, 0, stream>>>(y, bias, count, n);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuops::tf
