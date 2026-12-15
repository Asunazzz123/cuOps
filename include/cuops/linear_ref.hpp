#pragma once

#include <cmath>
#include <cstddef>
#include "linear_shape.hpp"

namespace cuops::tf {

namespace ref {

// Row-major X[M,K] and W[N,K]. For a slice of a packed QKV matrix,
// y points at its first column and output_stride spans the whole packed row.
inline void linear(const float* x, const float* weight, float* y,
                   int m, int n, int k, int output_stride = 0) {
    const int stride = output_stride == 0 ? n : output_stride;
    linear_detail::validate(x, weight, y, m, n, k, stride);
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            double sum = 0;
            for (int i = 0; i < k; ++i)
                sum += double(x[std::size_t(row) * k + i]) * weight[std::size_t(col) * k + i];
            y[std::size_t(row) * stride + col] = static_cast<float>(sum);
        }
    }
}

// Tanh approximation to GELU, matching the fused WMMA epilogue.
inline void bias_gelu_inplace(float* y, const float* bias, int m, int n) {
    if (!y || !bias || y == bias || m <= 0 || n <= 0)
        throw std::invalid_argument("bias_gelu requires Y[M,N] and bias[N]");
    for (std::size_t i = 0; i < std::size_t(m) * n; ++i) {
        const double x = double(y[i]) + bias[i % n];
        y[i] = static_cast<float>(0.5 * x *
            (1 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))));
    }
}

}  // namespace ref
}  // namespace cuops::tf
