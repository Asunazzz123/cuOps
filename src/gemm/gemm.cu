#include "cuops/ops/gemm.h"
#include "cuops/kernels.hpp"
#include "cuda_check.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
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

// A and B each contain 1024 halves. Half of the CTA loads each operand,
// with consecutive threads reading consecutive 16-byte chunks of a row.
constexpr int Vec = 8;
constexpr int Loads = BM * BK / Vec;
static_assert(BK % Vec == 0 && BN % Vec == 0 && BM == BN && 2 * Loads == TX * TY);

template<int Width, bool Transpose, int Pitch>
__device__ __forceinline__ void load_tile(const half* src, int rows, int cols, int ld,
                                         std::size_t row0, std::size_t col0, int chunk,
                                         float (*dst)[Pitch]) {
    constexpr int chunks_per_row = Width / Vec;
    const int r = chunk / chunks_per_row, c = chunk % chunks_per_row * Vec;
    const auto row = row0 + r, col = col0 + c;
    // Check the actual row address: batch offsets and odd strides can misalign it.
    const half* ptr = row < rows && col < cols ? src + row * ld + col : nullptr;
    float values[Vec];
    if (ptr && col + Vec <= cols && reinterpret_cast<std::uintptr_t>(ptr) % 16 == 0) {
        const uint4 v = *reinterpret_cast<const uint4*>(ptr);
        const unsigned words[] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < Vec / 2; ++i) {
            values[2*i] = __half2float(__ushort_as_half(static_cast<unsigned short>(words[i])));
            values[2*i+1] = __half2float(__ushort_as_half(static_cast<unsigned short>(words[i] >> 16)));
        }
    } else {
#pragma unroll
        for (int i = 0; i < Vec; ++i)
            values[i] = ptr && col + i < cols ? __half2float(ptr[i]) : 0.f;
    }
#pragma unroll
    for (int i = 0; i < Vec; ++i) {
        if constexpr (Transpose) dst[c + i][r] = values[i];
        else dst[r][c + i] = values[i];
    }
}
}  // namespace thread_tile

template<bool VectorizedLoad, class Output>
__device__ void gemm_thread_tile(const half* A, const half* B, Output* C,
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
        if constexpr (VectorizedLoad) {
            if (tid < Loads)
                load_tile<BK, false>(A, M, K, lda, m0, k0, tid, s_a);
            else if (transpose_b)
                load_tile<BK, true>(B, N, K, ldb, n0, k0, tid - Loads, s_b);
            else
                load_tile<BN, false>(B, K, N, ldb, k0, n0, tid - Loads, s_b);
        } else {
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

enum class TileMode { Baseline, ThreadScalar, ThreadVectorized };

template<class Output, TileMode Mode>
__global__ void custom_gemm_kernel(GemmBatch g) {
    constexpr int rows = Mode != TileMode::Baseline ? thread_tile::BM : TILE;
    // Grid y and z are limited to 65535 blocks each.
    for (unsigned i = blockIdx.z; i < g.batch_count; i += gridDim.z) {
        const auto* a = static_cast<const half*>(g.a[i]);
        const auto* b = static_cast<const half*>(g.b[i]);
        auto* c = static_cast<Output*>(g.c[i]);
        for (std::size_t y = blockIdx.y; y * rows < g.m; y += gridDim.y) {
            if constexpr (Mode == TileMode::Baseline) {
                gemm_tile<TILE>(a, b, c, g.m, g.n, g.k, g.lda, g.ldb, g.ldc, g.transpose_b, g.alpha, y);
            } else {
                constexpr bool vectorized_load = Mode == TileMode::ThreadVectorized;
                gemm_thread_tile<vectorized_load>(a, b, c, g.m, g.n, g.k, g.lda, g.ldb, g.ldc,
                                                  g.transpose_b, g.alpha, y);
            }
        }
    }
}

template<TileMode Mode>
static void launch_gemm(const GemmBatch& g, cudaStream_t stream) {
    if (!g.a || !g.b || !g.c || g.m <= 0 || g.n <= 0 || g.k <= 0 || g.batch_count <= 0 ||
        g.lda < g.k || g.ldb < (g.transpose_b ? g.k : g.n) || g.ldc < g.n)
        throw std::invalid_argument("invalid custom GEMM shape or stride");

    constexpr int rows = Mode != TileMode::Baseline ? thread_tile::BM : TILE;
    constexpr int cols = Mode != TileMode::Baseline ? thread_tile::BN : TILE;
    const dim3 block = Mode != TileMode::Baseline ? dim3(thread_tile::TX, thread_tile::TY) : dim3(TILE, TILE);
    const dim3 grid((g.n - 1) / cols + 1, std::min((g.m - 1) / rows + 1, 65535),
                    std::min(g.batch_count, 65535));
    if (g.output_type == CUDA_R_32F)
        custom_gemm_kernel<float, Mode><<<grid, block, 0, stream>>>(g);
    else if (g.output_type == CUDA_R_16F)
        custom_gemm_kernel<half, Mode><<<grid, block, 0, stream>>>(g);
    else
        throw std::invalid_argument("custom GEMM requires FP16 or FP32 output");
    CUDA_CHECK(cudaGetLastError());
}

void baseline_gemm(const GemmBatch& g, cudaStream_t stream) {
    launch_gemm<TileMode::Baseline>(g, stream);
}

void thread_tiled_gemm(const GemmBatch& g, cudaStream_t stream, bool vectorized_load) {
    if (vectorized_load)
        launch_gemm<TileMode::ThreadVectorized>(g, stream);
    else
        launch_gemm<TileMode::ThreadScalar>(g, stream);
}

}  // namespace cuops::tf
