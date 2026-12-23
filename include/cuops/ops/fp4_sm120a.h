#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace cuops::tf::fp4 {

struct View {
    const std::uint32_t* data;
    const std::uint32_t* scales;
};

void linear(View x, View w, float* y, int m, int n, int k, cudaStream_t stream);

void decode(View a, half* output, int rows, int k, cudaStream_t stream);

}  // namespace cuops::tf::fp4
