#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace cuops {

inline void check_cuda(cudaError_t status, const char* call, const char* file, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s:%d: %s: %s\n", file, line, call, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

}  // namespace cuops

#define CUDA_CHECK(call) ::cuops::check_cuda((call), #call, __FILE__, __LINE__)
