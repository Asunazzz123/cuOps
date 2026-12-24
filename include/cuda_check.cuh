#pragma once

#include <cuda_runtime.h>

#if defined(__INTELLISENSE__) && !defined(__CUDACC__)
// The host IntelliSense parser does not get CUDA's implicit declarations.
#include <device_launch_parameters.h>
void __syncthreads();
#endif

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
