#pragma once

#include "cuda_check.cuh"

#include <nvtx3/nvToolsExt.h>
#include <stdexcept>

namespace cuops {

class NvtxRange {
public:
    explicit NvtxRange(const char* name) {
        nvtxRangePushA(name);
    }
    ~NvtxRange() {
        nvtxRangePop();
    }

    NvtxRange(const NvtxRange&) = delete;
    NvtxRange& operator=(const NvtxRange&) = delete;
};

namespace detail {

struct TimingEvent {
    cudaEvent_t handle;

    TimingEvent() {
        CUDA_CHECK(cudaEventCreate(&handle));
    }
    ~TimingEvent() {
        CUDA_CHECK(cudaEventDestroy(handle));
    }

    TimingEvent(const TimingEvent&) = delete;
    TimingEvent& operator=(const TimingEvent&) = delete;
};

}  // namespace detail

// Launch once to warm up, then return the mean time per launch on the same stream.
template <typename Launch>
float benchmark_kernel_ms(const char* name, int repeats, Launch launch, cudaStream_t stream = nullptr) {
    if (repeats < 1) throw std::invalid_argument("benchmark needs at least one timed launch");
    {
        NvtxRange range("warmup");
        launch(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    detail::TimingEvent start, stop;
    {
        NvtxRange range(name);
        CUDA_CHECK(cudaEventRecord(start.handle, stream));
        for (int run = 0; run < repeats; ++run) {
            launch(stream);
        }
        CUDA_CHECK(cudaEventRecord(stop.handle, stream));
        CUDA_CHECK(cudaEventSynchronize(stop.handle));
    }
    float total_ms;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start.handle, stop.handle));
    return total_ms / repeats;
}

// Preserve the fixed-repeat API for callers with compile-time counts.
template <int Repeats, typename Launch>
float benchmark_kernel_ms(const char* name, Launch launch, cudaStream_t stream = nullptr) {
    static_assert(Repeats > 0, "benchmark needs at least one timed launch");
    return benchmark_kernel_ms(name, Repeats, launch, stream);
}

}  // namespace cuops
