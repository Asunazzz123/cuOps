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

// Thread tiling example: a 16x16 thread block owns a 64x64 output tile.
// Each thread keeps a 4x4 outer product in registers across all K tiles.
namespace thread_tile {
constexpr int BM = 64, BN = 64, BK = 16;
constexpr int TM = 4, TN = 4;
constexpr int TX = BN / TN, TY = BM / TM;
static_assert(BM % TM == 0 && BN % TN == 0 && TX * TY <= 1024);
}  // namespace thread_tile

template<class Input, class Output>
__device__ void gemm_tile_v2(const Input* A, const Input* B, Output* C,
                             int M, int N, int K, int lda, int ldb, int ldc,
                             bool transpose_b, float alpha, std::size_t tile_row) {
    using namespace thread_tile;
    __shared__ float s_a[BM][BK];
    __shared__ float s_b[BK][BN + 1];  // Padding for the transposed load.
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * TX + tx;
    const std::size_t m0 = tile_row * BM;
    const std::size_t n0 = std::size_t(blockIdx.x) * BN;
    float acc[TM][TN] = {};

    for (std::size_t k0 = 0; k0 < K; k0 += BK) {
        // 1. Cooperatively load 1024 elements per input, four per thread.
        //    Walk B in physical row order, but always store op(B) as [BK, BN].
        for (int t = tid; t < BM * BK; t += TX * TY) {
            const int r = t / BK, d = t % BK;
            s_a[r][d] = m0 + r < M && k0 + d < K
                ? float(A[(m0 + r) * lda + k0 + d]) : 0.0f;
        }

        // transpose_b 标记转置方式
        for (int t = tid; t < BK * BN; t += TX * TY) {
            const int d = transpose_b ? t % BK : t / BN;
            const int c = transpose_b ? t / BK : t % BN;
            const auto row = transpose_b ? n0 + c : k0 + d;
            const auto col = transpose_b ? k0 + d : n0 + c;
            s_b[d][c] = n0 + c < N && k0 + d < K
                ? float(B[row * ldb + col]) : 0.0f;
        }
        __syncthreads();

        // 2. For one reduction index, reuse four A and four B values in 16 FMAs.
        //    Interleaving keeps neighboring x threads on neighboring columns.
#pragma unroll
        for (int d = 0; d < BK; ++d) {
            float a[TM], b[TN];
#pragma unroll
            // SM Shared Memory -> SM reg
            for (int i = 0; i < TM; ++i) a[i] = s_a[ty + i * TY][d];
#pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = s_b[d][tx + j * TX];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                // SM reg calculation
                for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
            }
        }
        __syncthreads();  // All warps must finish reading before the next load.
    }

    // 3. Store only valid outputs. Thread (0,0) owns rows/cols {0,16,32,48}.
#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const auto row = m0 + ty + i * TY;
            const auto col = n0 + tx + j * TX;
            if (row < M && col < N)
                // 寄存器 -> Global Mem
                C[row * ldc + col] = static_cast<Output>(alpha * acc[i][j]);
        }
    }
}

// Keep the contiguous FP32 kernel callable with the original launch signature.
__global__ void kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    gemm_tile<16>(A, B, C, M, N, K, K, N, N, false, 1.0f, blockIdx.y);
}

namespace cuops::tf {

constexpr int TILE = kernels::gemm_tile;

template<class Output, bool ThreadTiled>
__global__ void custom_gemm_kernel(GemmBatch g) {
    constexpr int rows = ThreadTiled ? thread_tile::BM : TILE;
    // Grid y and z are limited to 65535 blocks each.
    for (unsigned i = blockIdx.z; i < g.batch_count; i += gridDim.z) {
        const auto* a = static_cast<const half*>(g.a[i]);
        const auto* b = static_cast<const half*>(g.b[i]);
        auto* c = static_cast<Output*>(g.c[i]);
        for (std::size_t y = blockIdx.y; y * rows < g.m; y += gridDim.y) {
            if constexpr (ThreadTiled)
                gemm_tile_v2(a, b, c, g.m, g.n, g.k, g.lda, g.ldb, g.ldc, g.transpose_b, g.alpha, y);
            else
                gemm_tile<TILE>(a, b, c, g.m, g.n, g.k, g.lda, g.ldb, g.ldc, g.transpose_b, g.alpha, y);
        }
    }
}

template<bool ThreadTiled>
static void launch_gemm(const GemmBatch& g, cudaStream_t stream) {
    if (!g.a || !g.b || !g.c || g.m <= 0 || g.n <= 0 || g.k <= 0 || g.batch_count <= 0 ||
        g.lda < g.k || g.ldb < (g.transpose_b ? g.k : g.n) || g.ldc < g.n)
        throw std::invalid_argument("invalid custom GEMM shape or stride");

    constexpr int rows = ThreadTiled ? thread_tile::BM : TILE;
    constexpr int cols = ThreadTiled ? thread_tile::BN : TILE;
    const dim3 block = ThreadTiled ? dim3(thread_tile::TX, thread_tile::TY) : dim3(TILE, TILE);
    const dim3 grid((g.n - 1) / cols + 1, std::min((g.m - 1) / rows + 1, 65535),
                    std::min(g.batch_count, 65535));
    if (g.output_type == CUDA_R_32F)
        custom_gemm_kernel<float, ThreadTiled><<<grid, block, 0, stream>>>(g);
    else if (g.output_type == CUDA_R_16F)
        custom_gemm_kernel<half, ThreadTiled><<<grid, block, 0, stream>>>(g);
    else
        throw std::invalid_argument("custom GEMM requires FP16 or FP32 output");
    CUDA_CHECK(cudaGetLastError());
}

void baseline_gemm(const GemmBatch& g, cudaStream_t stream) {
    launch_gemm<false>(g, stream);
}

void thread_tiled_gemm(const GemmBatch& g, cudaStream_t stream) {
    launch_gemm<true>(g, stream);
}

}  // namespace cuops::tf
