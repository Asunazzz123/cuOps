#pragma once

#include "cuops/kernels.hpp"
#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace cuops::tf::row_detail {
constexpr int threads = kernels::pointwise_threads;

inline std::size_t elements(int rows, int cols, const void* in, const void* out) {
    if (rows <= 0 || cols <= 0 || !in || !out) throw std::invalid_argument("invalid tensor");
    return std::size_t(rows) * cols;
}
inline int blocks(std::size_t count) {
    return int(std::min<std::size_t>(65535, 1 + (count - 1) / threads));
}

}  // namespace cuops::tf::row_detail
