#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "cuops/quant_format.hpp"

namespace cuops::tf {

bool mma_supported(Quant fmt);

// Prequantized X[M,K] and W[N,K], one FP32 scale per row (group = K).
// Accumulate INT8 in INT32, or E4M3 in FP32. Scale once and store FP16.
void mma_linear(const std::uint8_t* x, const float* xs, const std::uint8_t* w,
                const float* ws, half* y, int m, int n, int k,
                Quant fmt, cudaStream_t stream);

}  // namespace cuops::tf
