#include "cuops/kernels.hpp"
#include "cuops/ops/attention.h"
#include "cuops/attention_shape.hpp"
#include "cuda_check.cuh"

#include <cuda_fp16.h>
#include <math_constants.h>

// All GPU tensors use distinct contiguous storage, except the documented
// in-place RoPE/softmax. Inputs should be finite (softmax also accepts -inf).
namespace cuops::tf {
using kernels::elementwise_threads;
namespace attn_detail {

__device__ inline void rotate(const half* pair, half* out, float s, float c) {
    const float u = __half2float(pair[0]), v = __half2float(pair[1]);
    out[0] = __float2half_rn(u * c - v * s);
    out[1] = __float2half_rn(v * c + u * s);
}

template <bool Cache>
__global__ void rotate_kernel(const half* q, const half* k, const half* v,
                              half* out_q, half* out_k, half* cache_v, std::size_t pairs,
                              int seq, int capacity, int heads, int kv_heads, int dim,
                              int offset, float theta) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const int row = int(i / (dim / 2));
    const int d = int(i % (dim / 2)) * 2;
    const int token = row / heads, h = row % heads;
    const float freq = powf(theta, -float(d) / dim);
    float s, c;
    sincosf(float(offset + token % seq) * freq, &s, &c);
    rotate(q + i * 2, out_q + i * 2, s, c);
    if (h >= kv_heads) return;
    const auto src = (std::size_t(token) * kv_heads + h) * dim + d;
    if constexpr (Cache) {
        const auto slot = std::size_t(token / seq) * capacity + offset + token % seq;
        const auto dst = (slot * kv_heads + h) * dim + d;
        rotate(k + src, out_k + dst, s, c);
        cache_v[dst] = v[src];
        cache_v[dst + 1] = v[src + 1];
    } else {
        rotate(k + src, out_k + src, s, c);
    }
}

static __global__ void append_kernel(const half* k, const half* v, half* cache_k,
                                     half* cache_v, std::size_t n, std::size_t src_stride,
                                     std::size_t dst_stride, std::size_t offset) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto dst = (i / src_stride) * dst_stride + offset + i % src_stride;
    cache_k[dst] = k[i];
    cache_v[dst] = v[i];
}

}  // namespace attn_detail

// Adjacent-pair RoPE on [B,S,H,D] and [B,S,KV,D], D even. Each output can
// alias its corresponding input exactly: a thread owns both halves of a pair.
void rope_out(const half* q, const half* k, half* out_q, half* out_k, int batch, int seq,
              int heads, int kv_heads, int dim, int offset, float theta, cudaStream_t stream) {
    const auto n = attn_detail::rope_pairs(q, k, batch, seq, heads, kv_heads, dim, offset, theta);
    attn_detail::require(out_q && out_k && out_q != out_k && out_q != k && out_k != q,
                         "invalid RoPE outputs");
    attn_detail::rotate_kernel<false><<<attn_detail::blocks(n, elementwise_threads), elementwise_threads, 0, stream>>>(
        q, k, nullptr, out_q, out_k, nullptr, n, seq, 0, heads, kv_heads, dim, offset, theta);
    CUDA_CHECK(cudaGetLastError());
}

void rope(half* q, half* k, int batch, int seq, int heads, int kv_heads, int dim,
          int offset, float theta, cudaStream_t stream) {
    rope_out(q, k, q, k, batch, seq, heads, kv_heads, dim, offset, theta, stream);
}

// Rotate Q and write rotated K directly into the KV cache alongside V.
// Q may alias out_q. Cache position and RoPE position both start at offset.
void rope_append_kv(const half* q, const half* k, const half* v, half* out_q,
                    half* cache_k, half* cache_v, int batch, int seq, int capacity,
                    int heads, int kv_heads, int dim, int offset, float theta,
                    cudaStream_t stream) {
    const auto n = attn_detail::rope_pairs(q, k, batch, seq, heads, kv_heads, dim, offset, theta);
    attn_detail::append_count(k, v, cache_k, cache_v, batch, seq, capacity, kv_heads, dim, offset);
    attn_detail::require(out_q && out_q != k && out_q != v && out_q != cache_k && out_q != cache_v,
                         "invalid RoPE query output");
    attn_detail::rotate_kernel<true><<<attn_detail::blocks(n, elementwise_threads), elementwise_threads, 0, stream>>>(
        q, k, v, out_q, cache_k, cache_v, n, seq, capacity, heads, kv_heads, dim, offset, theta);
    CUDA_CHECK(cudaGetLastError());
}

// Copy [B,S,KV,D] into [B,capacity,KV,D] at positions [offset,offset+S).
void append_kv(const half* k, const half* v, half* cache_k, half* cache_v,
               int batch, int seq, int capacity, int kv_heads, int dim, int offset,
               cudaStream_t stream) {
    const auto n = attn_detail::append_count(k, v, cache_k, cache_v, batch, seq,
                                             capacity, kv_heads, dim, offset);
    const auto width = std::size_t(kv_heads) * dim;
    attn_detail::append_kernel<<<attn_detail::blocks(n, elementwise_threads), elementwise_threads, 0, stream>>>(
        k, v, cache_k, cache_v, n, seq * width, capacity * width, offset * width);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuops::tf
