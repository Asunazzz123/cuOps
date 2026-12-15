#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace cuops::tf::ref {

inline void embedding(const int* ids, const float* table, float* out, int rows, int cols, int vocab) {
    for (int i = 0; i < rows; ++i, out += cols) {
        if (ids[i] >= 0 && ids[i] < vocab)
            std::copy_n(table + std::size_t(ids[i]) * cols, cols, out);
        else std::fill_n(out, cols, 0.f);
    }
}

inline void norm(const float* x, const float* gamma, const float* beta, float* out,
                 int rows, int cols, float eps) {
    for (int r = 0; r < rows; ++r, x += cols, out += cols) {
        double mean = 0, sum = 0;
        if (beta) {
            for (int c = 0; c < cols; ++c) mean += x[c];
            mean /= cols;
        }
        for (int c = 0; c < cols; ++c) sum += (x[c] - mean) * (x[c] - mean);
        const double scale = 1 / std::sqrt(sum / cols + eps);
        for (int c = 0; c < cols; ++c)
            out[c] = float((x[c] - mean) * scale * gamma[c] + (beta ? beta[c] : 0.f));
    }
}

inline void swiglu(const float* gate, const float* up, float* y, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i)
        y[i] = float(gate[i] * double(up[i]) / (1 + std::exp(-double(gate[i]))));
}
}  // namespace cuops::tf::ref
