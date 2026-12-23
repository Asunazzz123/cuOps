#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>

namespace cuops::tf {

// ids outside [0,vocab) map to zero rows. Tensor layout is [rows,cols].
void embedding(const int* ids, const half* table, half* out, int rows, int cols,
               int vocab, cudaStream_t stream);

void rms_norm(const half* x, const half* gamma, half* out, int rows, int cols,
              float eps, cudaStream_t stream);

// residual may alias x. out must be a separate tensor.
void add_rms_norm(const half* x, const half* delta, const half* gamma,
                  half* residual, half* out, int rows, int cols, float eps, cudaStream_t stream);

void layer_norm(const half* x, const half* gamma, const half* beta, half* out,
                int rows, int cols, float eps, cudaStream_t stream);

void add(const half* x, const half* y, half* out, std::size_t n, cudaStream_t s);
void silu(const half* x, half* out, std::size_t n, cudaStream_t s);
void multiply(const half* x, const half* y, half* out, std::size_t n, cudaStream_t s);
void swiglu(const half* gate, const half* up, half* out, std::size_t n, cudaStream_t s);
// Finite logits. Break ties by choosing the lowest vocabulary index.
void greedy(const half* logits, int* ids, int rows, int vocab, cudaStream_t s);

}  // namespace cuops::tf
