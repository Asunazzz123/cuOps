#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "cuops/quant_format.hpp"

namespace cuops::tf {

// All operations are asynchronous on stream. Supply distinct contiguous
// buffers. Inputs must be finite. Allocate payload and scale arrays using
// quant_bytes(fmt, n, k) and quant_scales(n, k, group), respectively.
void quantize(const half* w, std::uint8_t* packed, float* scales, int n, int k,
              int group, Quant fmt, cudaStream_t stream);

void dequantize(const std::uint8_t* packed, const float* scales, half* w,
                int n, int k, int group, Quant fmt, cudaStream_t stream);

// X[M,K] times transpose(W[N,K]) -> Y[M,N]. W is prequantized.
void quant_linear(const half* x, const std::uint8_t* packed, const float* scales,
                  half* y, int m, int n, int k, int group, Quant fmt, cudaStream_t stream);

// Quantize both X and W with Quant::Int8 and the same group size. The bound
// protects the signed INT32 accumulator even for byte -128.
void w8a8_linear(const std::uint8_t* x, const float* xs, const std::uint8_t* w,
                 const float* ws, half* y, int m, int n, int k, int group,
                 cudaStream_t stream);

}  // namespace cuops::tf
