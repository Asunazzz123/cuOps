#include "cuops/ops/gemm.h"
#include "cuops/kernels.hpp"
#include "cuda_check.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <cstddef>
#include <stdexcept>

// Shared by the original FP32 entry point and the two attention GEMMs.
// One thread computes one output element. A, B and C may have padded rows.
template<int TILE, class Input, class Output>
__device__ void gemm_tile(const Input* A, const Input* B, Output* C,
                          int M, int N, int K, int lda, int ldb, int ldc,
                          bool transpose_b, float alpha, std::size_t tile_row) {
    __shared__ float s_a[TILE][TILE];
    __shared__ float s_b[TILE][TILE];

    const int tx = threadIdx.x, ty = threadIdx.y;
    const std::size_t row = tile_row * TILE + ty;
    const std::size_t col = std::size_t(blockIdx.x) * TILE + tx;
    float sum = 0.0f;

    for (std::size_t k = 0; k < K; k += TILE) {
        const auto a_col = k + tx;
        const auto b_row = k + ty;

        // Copy a tile of A and op(B), zero-padding partial tiles.
        s_a[ty][tx] = row < M && a_col < K ? float(A[row * lda + a_col]) : 0.0f;
        if (b_row < K && col < N) {
            const auto index = transpose_b ? col * ldb + b_row : b_row * ldb + col;
            s_b[ty][tx] = float(B[index]);
        } else {
            s_b[ty][tx] = 0.0f;
        }
        __syncthreads();

        for (int i = 0; i < TILE; ++i)
            sum += s_a[ty][i] * s_b[i][tx];

        __syncthreads();
    }
    if (row < M && col < N)
        C[row * ldc + col] = static_cast<Output>(alpha * sum);
}

// Keep the contiguous FP32 kernel callable with the original launch signature.
__global__ void kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    gemm_tile<16>(A, B, C, M, N, K, K, N, N, false, 1.0f, blockIdx.y);
}

namespace cuops::tf {

constexpr int TILE = kernels::gemm_tile;

template<class Output>
__global__ void custom_gemm_kernel(GemmBatch g) {
    // Grid y and z are limited to 65535 blocks each.
    for (unsigned i = blockIdx.z; i < g.batch_count; i += gridDim.z) {
        for (std::size_t y = blockIdx.y; y * TILE < g.m; y += gridDim.y) {
            gemm_tile<TILE>(static_cast<const half*>(g.a[i]), static_cast<const half*>(g.b[i]),
                      static_cast<Output*>(g.c[i]), g.m, g.n, g.k, g.lda, g.ldb, g.ldc,
                      g.transpose_b, g.alpha, y);
        }
    }
}

void custom_gemm(const GemmBatch& g, cudaStream_t stream) {
    if (!g.a || !g.b || !g.c || g.m <= 0 || g.n <= 0 || g.k <= 0 || g.batch_count <= 0 ||
        g.lda < g.k || g.ldb < (g.transpose_b ? g.k : g.n) || g.ldc < g.n)
        throw std::invalid_argument("invalid custom GEMM shape or stride");

    const dim3 block(TILE, TILE);
    const dim3 grid((g.n - 1) / TILE + 1, std::min((g.m - 1) / TILE + 1, 65535),
                    std::min(g.batch_count, 65535));
    if (g.output_type == CUDA_R_32F)
        custom_gemm_kernel<float><<<grid, block, 0, stream>>>(g);
    else if (g.output_type == CUDA_R_16F)
        custom_gemm_kernel<half><<<grid, block, 0, stream>>>(g);
    else
        throw std::invalid_argument("custom GEMM requires FP16 or FP32 output");
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuops::tf
