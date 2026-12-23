#pragma once

#include <climits>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace cuops::tf::attn_detail {

inline int blocks(std::size_t n, int threads) {
    return int((n - 1) / threads + 1);
}

// Input and cache tensors are contiguous [batch, time, heads, dim]. Capacity
// controls the stride between batches, whereas kv_len bounds the visible keys.
struct Shape {
    int seq, kv_len, heads, kv_heads, dim, capacity, rows;
    bool causal;
};

inline void require(bool valid, const char* msg) {
    if (!valid) throw std::invalid_argument(msg);
}

// Bound row launch counts and use size_t for tensor offsets in the kernels.
inline int rows(int batch, int seq, int heads, int dim) {
    require(batch > 0 && seq > 0 && heads > 0 && dim > 0 && dim <= 256,
            "attention requires positive dimensions and head dim <= 256");
    require(batch <= INT_MAX / seq / heads, "too many attention rows");
    return batch * seq * heads;
}

inline Shape shape(const void* q, const void* k, const void* v, const void* out,
                   int batch, int seq, int kv_len, int heads, int kv_heads, int dim,
                   bool causal, int capacity) {
    require(q && k && v && out, "null attention tensor");
    const int n = rows(batch, seq, heads, dim);
    if (capacity == 0) capacity = kv_len;
    require(kv_len > 0 && kv_len <= capacity && (!causal || seq <= kv_len),
            "attention needs 0 < kv_len <= capacity and causal seq <= kv_len");
    require(kv_heads > 0 && heads % kv_heads == 0, "kv_heads must divide heads");
    rows(batch, capacity, kv_heads, dim);
    return {seq, kv_len, heads, kv_heads, dim, capacity, n, causal};
}

inline std::size_t rope_pairs(const void* q, const void* k, int batch, int seq,
                              int heads, int kv_heads, int dim, int offset, float theta) {
    const int n = rows(batch, seq, heads, dim);
    require(q && k && q != k && kv_heads > 0 && heads % kv_heads == 0 && dim % 2 == 0,
            "RoPE needs separate Q/K, kv_heads dividing heads and even dim");
    require(offset >= 0 && offset <= INT_MAX - (seq - 1) && std::isfinite(theta) && theta >= 1,
            "invalid RoPE offset or base (theta must be >= 1)");
    return std::size_t(n) * (dim / 2);
}

inline std::size_t append_count(const void* k, const void* v, const void* cache_k,
                                const void* cache_v, int batch, int seq, int capacity,
                                int kv_heads, int dim, int offset) {
    rows(batch, capacity, kv_heads, dim);
    require(k && v && cache_k && cache_v && cache_k != cache_v,
            "invalid KV source or cache");
    require(seq > 0 && offset >= 0 && offset <= capacity - seq, "KV append out of bounds");
    return std::size_t(batch) * seq * kv_heads * dim;
}

inline void validate_softmax(const float* x, int count, int cols) {
    require(x && count > 0 && cols > 0, "invalid softmax matrix");
}

}  // namespace cuops::tf::attn_detail
