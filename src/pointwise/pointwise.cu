#include "row.cuh"
#include "cuops/ops/pointwise.h"
#include "cuops/primitives/reduction.cuh"
#include "cuda_check.cuh"
#include <cuda_fp16.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace cuops::tf {
namespace row_detail {

static __global__ void gather(const int* ids, const half* table, half* x,
                              std::size_t count, int cols, int vocab) {
    for (auto i = std::size_t(blockIdx.x) * threads + threadIdx.x; i < count;
         i += gridDim.x * threads) {
        int token = ids[i / cols];
        x[i] = unsigned(token) < unsigned(vocab) ?
            table[std::size_t(token) * cols + i % cols] : __float2half(0.f);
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
    const float peak = primitives::block_reduce<threads, true>(best);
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
void embedding(const int* ids, const half* table, half* out, int rows, int cols,
               int vocab, cudaStream_t stream) {
    const auto count = row_detail::elements(rows, cols, table, out);
    if (!ids || vocab <= 0 || out == table) throw std::invalid_argument("invalid embedding");
    row_detail::gather<<<row_detail::blocks(count), row_detail::threads, 0, stream>>>(
        ids, table, out, count, cols, vocab);
    CUDA_CHECK(cudaGetLastError());
}

void add(const half* x, const half* y, half* out, std::size_t n, cudaStream_t s) {
    row_detail::launch<row_detail::Op::Add>(x, y, out, n, s);
}
void silu(const half* x, half* out, std::size_t n, cudaStream_t s) {
    row_detail::launch<row_detail::Op::Silu>(x, nullptr, out, n, s);
}
void multiply(const half* x, const half* y, half* out, std::size_t n, cudaStream_t s) {
    row_detail::launch<row_detail::Op::Mul>(x, y, out, n, s);
}
void swiglu(const half* gate, const half* up, half* out, std::size_t n, cudaStream_t s) {
    row_detail::launch<row_detail::Op::SwiGLU>(gate, up, out, n, s);
}
// Finite logits. Break ties by choosing the lowest vocabulary index.
void greedy(const half* logits, int* ids, int rows, int vocab, cudaStream_t s) {
    row_detail::elements(rows, vocab, logits, ids);
    row_detail::top1<<<rows, row_detail::threads, 0, s>>>(logits, ids, vocab);
    CUDA_CHECK(cudaGetLastError());
}
}  // namespace cuops::tf
