#include "cuops/kernels.hpp"
#include "cuops/ops/attention.h"
#include "cuops/primitives/reduction.cuh"
#include "cuops/attention_shape.hpp"
#include "cuda_check.cuh"

#include <cuda_fp16.h>
#include <math_constants.h>

// All GPU tensors use distinct contiguous storage, except the documented
// in-place RoPE/softmax. Inputs should be finite (softmax also accepts -inf).
namespace cuops::tf {
namespace attn_detail {

constexpr int row_warps = kernels::attention_warps;
constexpr int row_threads = 32 * row_warps;

static __global__ void softmax_kernel(const float* x, float* out, int count, int cols) {
    const auto row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= unsigned(count)) return;
    const unsigned lane = threadIdx.x % 32;
    const float* ptr = x + std::size_t(row) * cols;
    float* dest = out + std::size_t(row) * cols;
    float max = -CUDART_INF_F;
    for (unsigned j = lane; j < unsigned(cols); j += 32) max = fmaxf(max, ptr[j]);
    max = primitives::warp_reduce<true>(max);
    float sum = 0;
    for (unsigned j = lane; j < unsigned(cols); j += 32) {
        const float p = max == -CUDART_INF_F ? 0.0f : expf(ptr[j] - max);
        dest[j] = p;
        sum += p;
    }
    sum = primitives::warp_reduce<false>(sum);
    if (sum > 0) {
        for (unsigned j = lane; j < unsigned(cols); j += 32) dest[j] /= sum;
    }
}

// A query row r belongs to one batch, time index and query head. GQA shares
// contiguous groups of query heads with one KV head, without repeating K/V.
struct Window {
    std::size_t first, stride;
    int visible;
};

__device__ inline Window window(int r, Shape s) {
    const int token = r / s.heads, b = token / s.seq;
    const int kv_head = (r % s.heads) / (s.heads / s.kv_heads);
    return {(std::size_t(b) * s.capacity * s.kv_heads + kv_head) * s.dim,
            std::size_t(s.kv_heads) * s.dim,
            s.causal ? s.kv_len - s.seq + token % s.seq + 1 : s.kv_len};
}

// Each lane owns up to eight features. The width specialization keeps the
// query and unnormalized numerator in registers, including non-32 tails.
template <int Width>
struct Fragment {
    float x[Width];

    __device__ void load(const half* ptr, int lane, int dim) {
#pragma unroll
        for (int i = 0; i < Width; ++i) {
            const int d = lane + i * 32;
            x[i] = d < dim ? __half2float(ptr[d]) : 0;
        }
    }

    __device__ float dot(const half* ptr, int lane, int dim) const {
        float part = 0;
#pragma unroll
        for (int i = 0; i < Width; ++i) {
            const int d = lane + i * 32;
            if (d < dim) part += x[i] * __half2float(ptr[d]);
        }
        return primitives::warp_reduce<false>(part);
    }

    __device__ void accumulate(const half* v, int lane, int dim, float old, float p) {
#pragma unroll
        for (int i = 0; i < Width; ++i) {
            const int d = lane + i * 32;
            if (d < dim) x[i] = old * x[i] + p * __half2float(v[d]);
        }
    }

    __device__ void store(half* ptr, int lane, int dim, float divisor) const {
#pragma unroll
        for (int i = 0; i < Width; ++i) {
            const int d = lane + i * 32;
            if (d < dim) ptr[d] = __float2half_rn(x[i] / divisor);
        }
    }
};

// Prefill: one warp per row. Decode: multiple warps split the KV history, then
// combine partial (max, denominator, numerator) triples in shared memory.
// The only global output is [B,S,H,D], with no quadratic score workspace.
template <int Width, bool Split>
__global__ void online_kernel(const half* q, const half* k, const half* v, half* out, Shape s) {
    constexpr int parts = Split ? kernels::attention_split_warps : 1;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row = Split ? int(blockIdx.x) : int(blockIdx.x * (blockDim.x / 32) + warp);
    if (row >= s.rows) return;  // CTA-uniform when Split is enabled.
    const auto w = window(row, s);
    const auto base = std::size_t(row) * s.dim;
    Fragment<Width> query, acc{};
    query.load(q + base, lane, s.dim);
    const float scale = rsqrtf(float(s.dim));
    float max = -CUDART_INF_F, sum = 0;
    for (unsigned j = Split ? warp : 0; j < unsigned(w.visible); j += parts) {
        const auto p = w.first + j * w.stride;
        const float score = query.dot(k + p, lane, s.dim) * scale;
        const float next = fmaxf(max, score);
        const float alpha = expf(max - next), beta = expf(score - next);
        sum = sum * alpha + beta;
        acc.accumulate(v + p, lane, s.dim, alpha, beta);
        max = next;
    }

    if constexpr (Split) {
        __shared__ float partial[parts][32 * Width + 2];
        if (lane == 0) {
            partial[warp][0] = max;
            partial[warp][1] = sum;
        }
#pragma unroll
        for (int i = 0; i < Width; ++i) partial[warp][2 + lane + 32 * i] = acc.x[i];
        __syncthreads();
        if (warp != 0) return;
        for (int t = 1; t < parts; ++t) max = fmaxf(max, partial[t][0]);
        sum = 0;
        acc = {};
        for (int t = 0; t < parts; ++t) {
            const float alpha = expf(partial[t][0] - max);
            sum += partial[t][1] * alpha;
#pragma unroll
            for (int i = 0; i < Width; ++i) acc.x[i] += partial[t][2 + lane + 32 * i] * alpha;
        }
    }
    acc.store(out + base, lane, s.dim, sum);
}

template <int Width>
__global__ void scores_kernel(const half* q, const half* k, float* scores, Shape s) {
    const int row = int(blockIdx.x);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto w = window(row, s);
    Fragment<Width> query;
    query.load(q + std::size_t(row) * s.dim, lane, s.dim);
    const float scale = rsqrtf(float(s.dim));
    for (unsigned j = warp; j < unsigned(s.kv_len); j += blockDim.x / 32) {
        const float x = j < unsigned(w.visible)
            ? query.dot(k + w.first + j * w.stride, lane, s.dim) * scale
            : -CUDART_INF_F;
        if (lane == 0) scores[std::size_t(row) * s.kv_len + j] = x;
    }
}

template <int Width>
__global__ void weighted_sum_kernel(const float* scores, const half* v, half* out, Shape s) {
    const int row = int(blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
    if (row >= s.rows) return;
    const int lane = threadIdx.x % 32;
    const auto w = window(row, s);
    Fragment<Width> acc{};
    for (int j = 0; j < w.visible; ++j) {
        const float p = scores[std::size_t(row) * s.kv_len + j];
        acc.accumulate(v + w.first + j * w.stride, lane, s.dim, 1, p);
    }
    acc.store(out + std::size_t(row) * s.dim, lane, s.dim, 1);
}

template <int Width>
inline void launch(const half* q, const half* k, const half* v, half* out, float* scores,
                   Shape s, cudaStream_t stream) {
    if (scores) {
        scores_kernel<Width><<<s.rows, kernels::elementwise_threads, 0, stream>>>(q, k, scores, s);
        CUDA_CHECK(cudaGetLastError());
        softmax_kernel<<<blocks(s.rows, row_warps), row_threads, 0, stream>>>(scores, scores, s.rows, s.kv_len);
        CUDA_CHECK(cudaGetLastError());
        weighted_sum_kernel<Width><<<blocks(s.rows, row_warps), row_threads, 0, stream>>>(scores, v, out, s);
    } else if (s.seq == 1 && s.kv_len >= kernels::attention_split_min_length) {
        online_kernel<Width, true><<<s.rows, kernels::attention_split_warps * 32, 0, stream>>>(q, k, v, out, s);
    } else {
        online_kernel<Width, false><<<blocks(s.rows, row_warps), row_threads, 0, stream>>>(q, k, v, out, s);
    }
    CUDA_CHECK(cudaGetLastError());
}

inline void dispatch(const half* q, const half* k, const half* v, half* out, float* scores,
                     Shape s, cudaStream_t stream) {
    if (s.dim <= 32) launch<1>(q, k, v, out, scores, s, stream);
    else if (s.dim <= 64) launch<2>(q, k, v, out, scores, s, stream);
    else if (s.dim <= 128) launch<4>(q, k, v, out, scores, s, stream);
    else launch<8>(q, k, v, out, scores, s, stream);
}

}  // namespace attn_detail

// In-place row softmax. Fully masked (-inf) rows become all zeros.
void softmax(float* x, int count, int cols, cudaStream_t stream) {
    softmax_out(x, x, count, cols, stream);
}

void softmax_out(const float* x, float* out, int count, int cols, cudaStream_t stream) {
    attn_detail::validate_softmax(x, count, cols);
    attn_detail::require(out != nullptr, "null softmax output");
    attn_detail::softmax_kernel<<<attn_detail::blocks(count, attn_detail::row_warps),
                                  attn_detail::row_threads, 0, stream>>>(x, out, count, cols);
    CUDA_CHECK(cudaGetLastError());
}

// Q, output [B,S,H,D], K,V [B,capacity,KV,D]. The first kv_len positions are
// valid. A causal query i sees through key kv_len - seq + i. 1 <= D <= 256.
void attention(const half* q, const half* k, const half* v, half* out,
               int batch, int seq, int kv_len, int heads, int kv_heads, int dim,
               bool causal, cudaStream_t stream, int capacity) {
    const auto s = attn_detail::shape(q, k, v, out, batch, seq, kv_len, heads, kv_heads,
                                      dim, causal, capacity);
    attn_detail::dispatch(q, k, v, out, nullptr, s, stream);
}

// The caller owns FP32 workspace [B,S,H,kv_len], left containing probabilities.
void attention_unfused(const half* q, const half* k, const half* v, half* out,
                       float* scores, int batch, int seq, int kv_len, int heads,
                       int kv_heads, int dim, bool causal, cudaStream_t stream,
                       int capacity) {
    attn_detail::require(scores != nullptr, "unfused attention needs scores workspace");
    const auto s = attn_detail::shape(q, k, v, out, batch, seq, kv_len, heads, kv_heads,
                                      dim, causal, capacity);
    attn_detail::dispatch(q, k, v, out, scores, s, stream);
}
}  // namespace cuops::tf
