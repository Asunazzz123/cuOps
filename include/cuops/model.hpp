#pragma once

#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace cuops::tf {

// One batch shares the same prefix length. 'capacity' includes the prefix.
struct Config {
    int batch, capacity, heads, kv_heads, dim, ffn, vocab, depth;
    float epsilon = 1.e-5f;
    float theta = 10000.f;

    void validate(int seq, int offset = 0) const {
        if (batch < 1 || seq < 1 || seq > capacity || offset < 0 || offset > capacity - seq ||
            heads < 1 || kv_heads < 1 || heads % kv_heads || dim < 2 || dim > 256 || dim % 2 ||
            ffn < 1 || vocab < 1 || depth < 1 || !(epsilon > 0 && std::isfinite(epsilon)) ||
            !(theta >= 1 && std::isfinite(theta)) || heads > INT_MAX / dim ||
            batch > INT_MAX / capacity / heads)
            throw std::invalid_argument("invalid decoder configuration or cache window");
        if (std::size_t(depth) > SIZE_MAX / 4 / batch / capacity / kv_heads / dim)
            throw std::length_error("KV cache exceeds addressable memory");
    }
    int hidden() const { return heads * dim; }
    int kv() const { return kv_heads * dim; }

    // Number of half elements, excluding logits and optional reference scores.
    std::size_t cache_size() const {
        validate(1);
        return std::size_t(2) * depth * batch * capacity * kv();
    }
    std::size_t workspace_size(int seq) const {
        validate(seq);
        const auto stride = 4ull * hidden() + 2ull * kv() + 2ull * ffn;
        if (stride > SIZE_MAX / 2 / batch / seq) throw std::length_error("decoder workspace overflow");
        return stride * batch * seq;
    }
};

template<class Vector, class Matrix>
struct Layer {
    Vector attn_norm, ffn_norm;          // [hidden]
    Matrix q, k, v, o;                   // [hidden or kv,hidden]
    Matrix gate, up, down;               // [ffn,hidden] x 2 and [hidden,ffn]
};

template<class Vector, class Matrix>
struct Model {
    Vector embedding, final_norm;         // [vocab,hidden], [hidden]
    std::vector<Layer<Vector, Matrix>> layers;
    Matrix lm_head;                       // [vocab,hidden]
};
}  // namespace cuops::tf
