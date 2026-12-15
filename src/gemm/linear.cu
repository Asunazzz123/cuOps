#include "cuops/ops/linear.h"
#include "cuops/linear_shape.hpp"
#include <algorithm>
#include <cstdint>
#include <string>
#include <type_traits>

namespace cuops::tf {

void check_cublas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + " failed with cuBLAS status " +
                  std::to_string(static_cast<int>(status)));
}

// Contiguous X[M,K], W[N,K]. Output Y[M,N] may be a column slice of a packed
// tensor. The caller owns the handle, uses host scalars, and serializes access.
// Changing its stream also resets any custom cuBLAS workspace.
template<class T>
void linear(cublasHandle_t handle, const T* x, const T* weight, T* y,
            int m, int n, int k, cudaStream_t stream, int output_stride) {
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

template void linear<half>(cublasHandle_t, const half*, const half*, half*,
    int, int, int, cudaStream_t, int);
template void linear<__nv_bfloat16>(cublasHandle_t, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*,
    int, int, int, cudaStream_t, int);
template void linear<float>(cublasHandle_t, const float*, const float*, float*,
    int, int, int, cudaStream_t, int);

}  // namespace cuops::tf
