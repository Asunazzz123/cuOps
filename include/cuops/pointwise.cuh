#pragma once

#include "cuda_check.cuh"
#include <cuda_fp16.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace cuops::tf {
namespace row_detail {

constexpr int threads = 256;

inline std::size_t elements(int rows, int cols, const void* in, const void* out) {
    if (rows <= 0 || cols <= 0 || !in || !out) throw std::invalid_argument("invalid tensor");
    return std::size_t(rows) * cols;
}
inline int blocks(std::size_t count) {
    return int(std::min<std::size_t>(65535, 1 + (count - 1) / threads));
}

static __global__ void gather(const int* ids, const half* table, half* x,
                              std::size_t count, int cols, int vocab) {
    for (auto i = std::size_t(blockIdx.x) * threads + threadIdx.x; i < count;
         i += gridDim.x * threads) {
        int token = ids[i / cols];
        x[i] = unsigned(token) < unsigned(vocab) ?
            table[std::size_t(token) * cols + i % cols] : __float2half(0.f);
    }
}

template<bool Max>
__device__ inline float reduce(float x) {
    __shared__ float partial[threads / 32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    #pragma unroll
    for (int delta = 16; delta; delta /= 2) {
        const float other = __shfl_xor_sync(0xffffffffu, x, delta);
        x = Max ? fmaxf(x, other) : x + other;
    }
    if (lane == 0) partial[warp] = x;
    __syncthreads();
    x = lane < threads / 32 ? partial[lane] : (Max ? -CUDART_INF_F : 0.f);
    // All warps consume the same partials. Finish reading before reuse.
    __syncthreads();
    #pragma unroll
    for (int delta = 16; delta; delta /= 2) {
        const float other = __shfl_xor_sync(0xffffffffu, x, delta);
        x = Max ? fmaxf(x, other) : x + other;
    }
    return x;
}

// One CTA owns a token. Fused mode stores the rounded residual stream and
// normalizes that exact value, so the split and fused paths agree at FP16.
template<bool Residual, bool Layer>
__global__ void norm(const half* x, const half* delta, const half* gamma, const half* beta,
                     half* residual, half* out, int cols, float eps) {
    const auto base = std::size_t(blockIdx.x) * cols;
    float mean = 0, sum = 0;
    if constexpr (Layer) {
        for (unsigned c = threadIdx.x; c < unsigned(cols); c += threads)
            mean += __half2float(x[base + c]);
        mean = reduce<false>(mean) / cols;
    }
    for (unsigned c = threadIdx.x; c < unsigned(cols); c += threads) {
        half h = x[base + c];
        if constexpr (Residual) {
            h = __hadd(h, delta[base + c]);
            residual[base + c] = h;
        }
        const float v = __half2float(h) - mean;
        sum = fmaf(v, v, sum);
    }
    const float inv = rsqrtf(reduce<false>(sum) / cols + eps);
    for (unsigned c = threadIdx.x; c < unsigned(cols); c += threads) {
        const float v = __half2float((Residual ? residual : x)[base + c]);
        const float shift = Layer ? __half2float(beta[c]) : 0.f;
        out[base + c] = __float2half_rn((v - mean) * inv * __half2float(gamma[c]) + shift);
    }
}

enum class Op { Add, Silu, Mul, SwiGLU };

template<Op Kind>
__global__ void map(const half* x, const half* y, half* out, std::size_t count) {
    for (auto i = std::size_t(blockIdx.x) * threads + threadIdx.x; i < count;
         i += gridDim.x * threads) {
        float v = __half2float(x[i]);
        if constexpr (Kind == Op::Silu || Kind == Op::SwiGLU) v /= 1.f + expf(-v);
        if constexpr (Kind == Op::Mul || Kind == Op::SwiGLU) v *= __half2float(y[i]);
        if constexpr (Kind == Op::Add) v += __half2float(y[i]);
        out[i] = __float2half_rn(v);
    }
}

template<Op Kind>
inline void launch(const half* x, const half* y, half* out, std::size_t n, cudaStream_t stream) {
    if (!x || !out || !n || (!y && Kind != Op::Silu))
        throw std::invalid_argument("invalid elementwise input");
    map<Kind><<<blocks(n), threads, 0, stream>>>(x, y, out, n);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void top1(const half* logits, int* ids, int cols) {
    const half* row = logits + std::size_t(blockIdx.x) * cols;
    float best = -CUDART_INF_F;
    for (unsigned i = threadIdx.x; i < unsigned(cols); i += threads)
        best = fmaxf(best, __half2float(row[i]));
    const float peak = reduce<true>(best);
    __shared__ int pos;
    if (threadIdx.x == 0) pos = cols;
    __syncthreads();
    if (best == peak) {
        for (unsigned i = threadIdx.x; i < unsigned(cols); i += threads)
            if (__half2float(row[i]) == peak) { atomicMin(&pos, int(i)); break; }
    }
    __syncthreads();
    if (threadIdx.x == 0) ids[blockIdx.x] = pos;
}

}  // namespace row_detail

// ids outside [0,vocab) map to zero rows. Tensor layout is [rows,cols].
inline void embedding(const int* ids, const half* table, half* out, int rows, int cols,
                      int vocab, cudaStream_t stream) {
    const auto count = row_detail::elements(rows, cols, table, out);
    if (!ids || vocab <= 0 || out == table) throw std::invalid_argument("invalid embedding");
    row_detail::gather<<<row_detail::blocks(count), row_detail::threads, 0, stream>>>(
        ids, table, out, count, cols, vocab);
    CUDA_CHECK(cudaGetLastError());
}

inline void rms_norm(const half* x, const half* gamma, half* out, int rows, int cols,
                     float eps, cudaStream_t stream) {
    row_detail::elements(rows, cols, x, out);
    if (!gamma || !(eps > 0 && std::isfinite(eps))) throw std::invalid_argument("invalid RMSNorm");
    row_detail::norm<false, false><<<rows, row_detail::threads, 0, stream>>>(
        x, nullptr, gamma, nullptr, nullptr, out, cols, eps);
    CUDA_CHECK(cudaGetLastError());
}

// residual may alias x. out must be a separate tensor.
inline void add_rms_norm(const half* x, const half* delta, const half* gamma,
                         half* residual, half* out, int rows, int cols, float eps, cudaStream_t stream) {
    row_detail::elements(rows, cols, x, out);
    if (!gamma || !delta || !residual || out == residual || !(eps > 0 && std::isfinite(eps)))
        throw std::invalid_argument("invalid Add+RMSNorm");
    row_detail::norm<true, false><<<rows, row_detail::threads, 0, stream>>>(
        x, delta, gamma, nullptr, residual, out, cols, eps);
    CUDA_CHECK(cudaGetLastError());
}

inline void layer_norm(const half* x, const half* gamma, const half* beta, half* out,
                       int rows, int cols, float eps, cudaStream_t stream) {
    row_detail::elements(rows, cols, x, out);
    if (!gamma || !beta || !(eps > 0 && std::isfinite(eps))) throw std::invalid_argument("invalid LayerNorm");
    row_detail::norm<false, true><<<rows, row_detail::threads, 0, stream>>>(
        x, nullptr, gamma, beta, nullptr, out, cols, eps);
    CUDA_CHECK(cudaGetLastError());
}

inline void add(const half* x, const half* y, half* out, std::size_t n, cudaStream_t s) {
    row_detail::launch<row_detail::Op::Add>(x, y, out, n, s);
}
inline void silu(const half* x, half* out, std::size_t n, cudaStream_t s) {
    row_detail::launch<row_detail::Op::Silu>(x, nullptr, out, n, s);
}
inline void multiply(const half* x, const half* y, half* out, std::size_t n, cudaStream_t s) {
    row_detail::launch<row_detail::Op::Mul>(x, y, out, n, s);
}
inline void swiglu(const half* gate, const half* up, half* out, std::size_t n, cudaStream_t s) {
    row_detail::launch<row_detail::Op::SwiGLU>(gate, up, out, n, s);
}
// Finite logits. Break ties by choosing the lowest vocabulary index.
inline void greedy(const half* logits, int* ids, int rows, int vocab, cudaStream_t s) {
    row_detail::elements(rows, vocab, logits, ids);
    row_detail::top1<<<rows, row_detail::threads, 0, s>>>(logits, ids, vocab);
    CUDA_CHECK(cudaGetLastError());
}
}  // namespace cuops::tf
