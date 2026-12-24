#pragma once

#include <cuda_runtime.h>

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
};

// FP32 accumulation. The caller owns the tables and all matrix storage.
void custom_gemm(const GemmBatch& batch, cudaStream_t stream);

}  // namespace cuops::tf
