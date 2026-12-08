#include "cuda_check.cuh"
#include "cuda_profile.cuh"
#include "yaml.h"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <vector>

constexpr int kTaps = 5;
constexpr int kRadius = kTaps / 2;

struct Filter {
    float taps[kTaps];
};

// Centered convolution: y[i] = sum_k h[k] * x[i + radius - k], with zero padding.
__global__ void conv1d(const float* input, float* output, int length, Filter filter) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= length) {
        return;
    }

    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kTaps; ++k) {
        const int source = i + kRadius - k;
        if (source >= 0 && source < length) {
            sum += filter.taps[k] * input[source];
        }
    }
    output[i] = sum;
}

// The sample inputs and weights are small binary fractions, so equality is exact.
bool verify(const std::vector<float>& input, const std::vector<float>& output, Filter filter) {
    const int length = static_cast<int>(input.size());
    for (int i = 0; i < length; ++i) {
        double expected = 0.0;
        for (int offset = -kRadius; offset <= kRadius; ++offset) {
            const int source = i + offset;
            if (source >= 0 && source < length) {
                expected += static_cast<double>(input[source]) * filter.taps[kRadius - offset];
            }
        }
        if (output[i] != expected) {
            std::fprintf(stderr, "Mismatch at %d: GPU=%g CPU=%g\n", i, output[i], expected);
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc > 2) {
        std::fprintf(stderr, "Usage: %s [device.yaml]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const char* path = argc == 2 ? argv[1] : CUOPS_DEFAULT_DEVICE_CONFIG;
    int threads;
    try {
        threads = cuops::Settings(path).get_int("conv1d_threads_per_block");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s: %s\n", path, e.what());
        return EXIT_FAILURE;
    }
    int device, max_threads;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&max_threads, cudaDevAttrMaxThreadsPerBlock, device));
    if (threads < 1 || threads > max_threads) {
        std::fprintf(stderr, "%s: conv1d_threads_per_block must be in [1, %d]\n", path, max_threads);
        return EXIT_FAILURE;
    }
    constexpr int length = (1 << 24) + 1;  // Exercise a partially filled last block.
    constexpr int repeats = 50;
    const int blocks = (length + threads - 1) / threads;
    constexpr std::size_t bytes = length * sizeof(float);
    const Filter filter{{0.0625f, -0.125f, 0.5f, 0.25f, 0.125f}};

    std::vector<float> input(length), output(length);
    for (int i = 0; i < length; ++i) {
        input[i] = static_cast<float>(i % 251 - 125) / 128.0f;
    }

    float *device_input, *device_output;
    CUDA_CHECK(cudaMalloc(&device_input, bytes));
    CUDA_CHECK(cudaMalloc(&device_output, bytes));
    {
        cuops::NvtxRange range("H2D");
        CUDA_CHECK(cudaMemcpy(device_input, input.data(), bytes, cudaMemcpyHostToDevice));
    }

    auto launch = [&](cudaStream_t stream) {
        conv1d<<<blocks, threads, 0, stream>>>(device_input, device_output, length, filter);
        CUDA_CHECK(cudaGetLastError());
    };
    const float mean_ms = cuops::benchmark_kernel_ms<repeats>("conv1d", launch);

    {
        cuops::NvtxRange range("D2H");
        CUDA_CHECK(cudaMemcpy(output.data(), device_output, bytes, cudaMemcpyDeviceToHost));
    }

    CUDA_CHECK(cudaFree(device_output));
    CUDA_CHECK(cudaFree(device_input));

    if (!verify(input, output, filter)) {
        return EXIT_FAILURE;
    }
    std::printf("PASS  N=%d  launches=%d  mean kernel time=%.4f ms\n",
                length, repeats, mean_ms);
    return EXIT_SUCCESS;
}
