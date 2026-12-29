#pragma once

#include <cuda_runtime.h>
#include <cuda_pipeline.h>
namespace cuops::tf {

// Row-major C[M,N] = alpha * A[M,K] * op(B). Each table lives on the GPU
// and contains batch_count device pointers. Strides are in elements.
// A and B are FP16. B is stored as [N,K] when transpose_b, otherwise [K,N].
struct GemmBatch {
    const void* const* a;
    const void* const* b;
    void* const* c;
    int m, n, k;
    int lda, ldb, ldc;
    int batch_count;
    bool transpose_b;
    float alpha;
    cudaDataType output_type;  // CUDA_R_32F or CUDA_R_16F
    // Set only when every A, B and C base pointer is 16-byte aligned.
    bool aligned16 = false;
};

// FP32 accumulation. The caller owns the tables and all matrix storage.
void custom_gemm(const GemmBatch& batch, cudaStream_t stream);
void baseline_gemm(const GemmBatch& batch, cudaStream_t stream);

// Explicit candidates for tuning. Unsupported shapes use baseline_gemm.
// SplitK8 requires batch_count*8*4*128 scratch floats distinct from A, B, C.
// Without enough scratch, decode PV uses an in-block reduction.
enum class GemmAlgo { Auto, Wmma, Mma, Mma32, BlockReduce, SplitK8 };
void optimized_gemm(const GemmBatch& batch, cudaStream_t stream, GemmAlgo algo,
                    float* workspace = nullptr, size_t workspace_floats = 0);

// Same contract, with a 64x64 block tile and a 4x4 per-thread accumulator.
// Vectorized loads read eight FP16 values per aligned 16-byte chunk.
// Partial or misaligned chunks fall back to scalar loads. Stores stay scalar.
void thread_tiled_gemm(const GemmBatch& batch, cudaStream_t stream, bool vectorized_load = false);

}  // namespace cuops::tf
