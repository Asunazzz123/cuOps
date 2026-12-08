#include "cuda_profile.cuh"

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

int main() {
    constexpr int length = (1 << 24) + 1;
    constexpr int threads = 256;
    constexpr int blocks = (length + threads - 1) / threads;
    constexpr int repeats = 50;
    constexpr std::size_t bytes = length * sizeof(float);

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

    const float mean_ms = cuops::benchmark_kernel_ms<repeats>("relu", [&](cudaStream_t stream) {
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

    std::printf("PASS  N=%d  launches=%d  mean kernel time=%.4f ms\n", length, repeats, mean_ms);
    if (mean_ms > 0.0f) {
        const double bandwidth_gb_s = 2.0 * bytes / (mean_ms * 1.0e6);
        std::printf("Effective bandwidth: %.2f GB/s\n", bandwidth_gb_s);
    }
    return EXIT_SUCCESS;
}
