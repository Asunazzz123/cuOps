#pragma once

#include <stdexcept>

namespace cuops::tf {

namespace linear_detail {
inline void validate(const void* x, const void* weight, const void* y,
                     int m, int n, int k, int stride) {
    if (!x || !weight || !y || x == y || weight == y)
        throw std::invalid_argument("linear requires inputs and a separate output");
    if (m <= 0 || n <= 0 || k <= 0 || stride < n)
        throw std::invalid_argument("linear requires positive M,N,K and output stride >= N");
}
}  // namespace linear_detail
}  // namespace cuops::tf
