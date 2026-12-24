#include "cuda_profile.cuh"
#include "cuops/settings.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void relu_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = fmaxf(input[idx], 0.0f);
    }
}

int main(int argc, char** argv) try {
    const auto [length, repeats, threads] = cuops::example_settings("relu", argc, argv);
    const int blocks = 1 + (length - 1) / threads;
    const std::size_t bytes = std::size_t(length) * sizeof(float);

    std::vector<float> input(length), output(length);
    for (int i = 0; i < length; ++i) {
        input[i] = static_cast<float>(i % 251 - 125);
    }

    float *device_input, *device_output;
    CUDA_CHECK(cudaMalloc(&device_input, bytes));
    CUDA_CHECK(cudaMalloc(&device_output, bytes));
    {
        cuops::NvtxRange range("relu H2D");
        CUDA_CHECK(cudaMemcpy(device_input, input.data(), bytes, cudaMemcpyHostToDevice));
    }

    const float mean_ms = cuops::benchmark_kernel_ms("relu", repeats, [&](cudaStream_t stream) {
        relu_kernel<<<blocks, threads, 0, stream>>>(device_input, device_output, length);
        CUDA_CHECK(cudaGetLastError());
    });

    {
        cuops::NvtxRange range("relu D2H");
        CUDA_CHECK(cudaMemcpy(output.data(), device_output, bytes, cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaFree(device_output));
    CUDA_CHECK(cudaFree(device_input));

    for (int i = 0; i < length; ++i) {
        const float expected = input[i] > 0.0f ? input[i] : 0.0f;
        if (output[i] != expected) {
            std::fprintf(stderr, "Mismatch at %d: GPU=%g CPU=%g\n", i, output[i], expected);
            return EXIT_FAILURE;
        }
    }

    std::printf("PASS  N=%d  threads=%d  launches=%d  mean kernel time=%.4f ms\n", length, threads, repeats, mean_ms);
    if (mean_ms > 0.0f) {
        const double bandwidth_gb_s = 2.0 * bytes / (mean_ms * 1.0e6);
        std::printf("Effective bandwidth: %.2f GB/s\n", bandwidth_gb_s);
    }
    return EXIT_SUCCESS;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return EXIT_FAILURE;
}
