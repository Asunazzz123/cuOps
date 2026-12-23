#pragma once

#include "attention_shape.hpp"

#include <algorithm>
#include <vector>

namespace cuops::tf::ref {

inline void rope(float* q, float* k, int batch, int seq, int heads, int kv_heads, int dim,
                 int offset, float theta) {
    attn_detail::rope_pairs(q, k, batch, seq, heads, kv_heads, dim, offset, theta);
    auto rotate = [&](float* x, int h) {
        for (int t = 0; t < batch * seq; ++t) {
            for (int d = 0; d < dim; d += 2) {
                const double a = (offset + t % seq) / std::pow(double(theta), double(d) / dim);
                const double c = std::cos(a), s = std::sin(a);
                for (int i = 0; i < h; ++i) {
                    float* pair = x + (std::size_t(t) * h + i) * dim + d;
                    const double u = pair[0], v = pair[1];
                    pair[0] = float(c * u - s * v);
                    pair[1] = float(s * u + c * v);
                }
            }
        }
    };
    rotate(q, heads);
    rotate(k, kv_heads);
}

inline void append_kv(const float* k, const float* v, float* cache_k, float* cache_v,
                      int batch, int seq, int capacity, int kv_heads, int dim, int offset) {
    attn_detail::append_count(k, v, cache_k, cache_v, batch, seq, capacity, kv_heads, dim, offset);
    const auto width = std::size_t(kv_heads) * dim;
    for (int b = 0; b < batch; ++b) {
        const auto src = std::size_t(b) * seq * width;
        const auto dst = (std::size_t(b) * capacity + offset) * width;
        std::copy_n(k + src, seq * width, cache_k + dst);
        std::copy_n(v + src, seq * width, cache_v + dst);
    }
}

// Input may contain -infinity to mask columns. Fully masked rows return zero.
inline void softmax(float* x, int count, int cols) {
    attn_detail::validate_softmax(x, count, cols);
    for (int r = 0; r < count; ++r) {
        float* row = x + std::size_t(r) * cols;
        const double max = *std::max_element(row, row + cols);
        double sum = 0;
        for (int j = 0; j < cols; ++j) {
            row[j] = std::isfinite(max) ? float(std::exp(row[j] - max)) : 0.0f;
            sum += row[j];
        }
        if (sum) {
            for (int j = 0; j < cols; ++j) row[j] = float(row[j] / sum);
        }
    }
}

// Deliberately materialize one row of logits in double, independent of the
// GPU's online state. Causal queries occupy the final seq positions in KV.
inline void attention(const float* q, const float* k, const float* v, float* out,
                      int batch, int seq, int kv_len, int heads, int kv_heads, int dim,
                      bool causal, int capacity = 0) {
    const auto s = attn_detail::shape(q, k, v, out, batch, seq, kv_len, heads, kv_heads,
                                      dim, causal, capacity);
    std::vector<double> scores(kv_len), acc(dim);
    const auto stride = std::size_t(kv_heads) * dim;
    for (int r = 0; r < s.rows; ++r) {
        const int token = r / heads, h = (r % heads) / (heads / kv_heads);
        const auto start = std::size_t(token / seq) * s.capacity * stride + std::size_t(h) * dim;
        const int visible = causal ? kv_len - seq + token % seq + 1 : kv_len;
        const auto base = std::size_t(r) * dim;
        for (int j = 0; j < visible; ++j) {
            const auto p = start + j * stride;
            double dot = 0;
            for (int d = 0; d < dim; ++d) dot += double(q[base + d]) * k[p + d];
            scores[j] = dot / std::sqrt(double(dim));
        }
        const double max = *std::max_element(scores.begin(), scores.begin() + visible);
        std::fill(acc.begin(), acc.end(), 0.0);
        double denom = 0;
        for (int j = 0; j < visible; ++j) {
            const double p = std::exp(scores[j] - max);
            denom += p;
            for (int d = 0; d < dim; ++d) acc[d] += p * v[start + j * stride + d];
        }
        for (int d = 0; d < dim; ++d) out[base + d] = float(acc[d] / denom);
    }
}

}  // namespace cuops::tf::ref
