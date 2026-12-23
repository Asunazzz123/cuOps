#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

namespace cuops::tf {

void check_cublas(cublasStatus_t status, const char* operation);

// Contiguous X[M,K], W[N,K]. Output Y[M,N] may be a column slice of a packed
// tensor. The caller owns the handle, uses host scalars, and serializes access.
// Changing its stream also resets any custom cuBLAS workspace.
template<class T>
void linear(cublasHandle_t handle, const T* x, const T* weight, T* y,
            int m, int n, int k, cudaStream_t stream, int output_stride = 0);

void linear_wmma(const half* x, const half* weight, half* y,
                 int m, int n, int k, cudaStream_t stream, bool use_async = true);

void linear_bias_gelu_wmma(const half* x, const half* weight, const half* bias, half* y,
                           int m, int n, int k, cudaStream_t stream);

void bias_gelu_inplace(half* y, const half* bias, int m, int n, cudaStream_t stream);

}  // namespace cuops::tf
