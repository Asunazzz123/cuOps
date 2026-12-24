#pragma once
#include "cuda_profile.cuh"
#include "cuops/settings.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cuops::bench {

template<class T>
class Buffer {
    T* ptr_ = nullptr;
    size_t count_ = 0;
public:
    explicit Buffer(size_t count = 0) : count_(count) {
        if (count > SIZE_MAX / sizeof(T)) throw std::length_error("buffer overflow");
        if (count) CUDA_CHECK(cudaMalloc(&ptr_, sizeof(T) * count));
    }
    ~Buffer() { if (ptr_) CUDA_CHECK(cudaFree(ptr_)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& src) noexcept
        : ptr_(std::exchange(src.ptr_, nullptr)), count_(std::exchange(src.count_, 0)) {}
    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    size_t size() const { return count_; }
    void upload(const std::vector<T>& v, cudaStream_t s) {
        if (v.size() != count_) throw std::length_error("upload size mismatch");
        if (count_) CUDA_CHECK(cudaMemcpyAsync(ptr_, v.data(), count_ * sizeof(T), cudaMemcpyHostToDevice, s));
        // Also safe for temporaries and pinned host arrays. Never called in timed regions.
        CUDA_CHECK(cudaStreamSynchronize(s));
    }
    std::vector<T> download(cudaStream_t s) const {
        std::vector<T> v(count_);
        if (count_) CUDA_CHECK(cudaMemcpyAsync(v.data(), ptr_, count_ * sizeof(T), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        return v;
    }
};

inline std::vector<float> random_floats(size_t count, unsigned seed, float amplitude = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-amplitude, amplitude);
    std::vector<float> v(count);
    for (float& a : v) a = dist(rng);
    return v;
}
inline std::vector<half> to_half(const std::vector<float>& v) {
    std::vector<half> h(v.size());
    std::transform(v.begin(), v.end(), h.begin(), [](float x){ return __float2half(x); });
    return h;
}
inline std::vector<float> to_float(const std::vector<half>& v) {
    std::vector<float> f(v.size());
    std::transform(v.begin(), v.end(), f.begin(), [](half x){ return __half2float(x); });
    return f;
}

template<class T, class U>
void check(const std::string& label, const std::vector<T>& actual,
           const std::vector<U>& expected, float atol, float rtol) {
    if (actual.size() != expected.size() || actual.empty())
        throw std::length_error(label + " invalid check size");
    double max_abs = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        double a = static_cast<float>(actual[i]), e = static_cast<float>(expected[i]);
        double diff = std::abs(a - e);
        if (!std::isfinite(diff) || diff > atol + rtol * std::abs(e))
            throw std::runtime_error(label + " mismatch at " + std::to_string(i) +
                " actual=" + std::to_string(a) + " expected=" + std::to_string(e));
        max_abs = std::max(max_abs, diff);
    }
    std::fprintf(stderr, "PASS %s n=%zu max_abs=%.6g\n", label.c_str(), actual.size(), max_abs);
}

inline void blas_check(cublasStatus_t rc) {
    if (rc != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS setup failed: " + std::to_string(static_cast<int>(rc)));
}

struct Suite : Timing {
    const RuntimeSettings& config;
    bool check_only = false;
    cudaStream_t stream{};
    cublasHandle_t handle{};
    cudaDeviceProp device{};
    int runtime{}, driver{};
    Suite(const RuntimeSettings& settings, bool quick_run)
        : Timing(quick_run ? settings.quick_benchmark : settings.benchmark),
          config(settings) {
        int id;
        CUDA_CHECK(cudaGetDevice(&id));
        CUDA_CHECK(cudaGetDeviceProperties(&device, id));
        CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
        CUDA_CHECK(cudaDriverGetVersion(&driver));
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        blas_check(cublasCreate(&handle));
        blas_check(cublasSetStream(handle, stream));
        // Keep split-K reductions at the requested accumulator precision.
        blas_check(cublasSetMathMode(handle, static_cast<cublasMath_t>(
            CUBLAS_DEFAULT_MATH | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)));
    }
    Suite(const Suite&) = delete;
    Suite& operator=(const Suite&) = delete;
    ~Suite() {
        cublasDestroy(handle);
        CUDA_CHECK(cudaStreamDestroy(stream));
    }

    // A sample is one event interval divided by the number of repetitions.
    // Report percentiles across samples, not the latency of individual launches.
    template<class F>
    void measure(const std::string& op, const std::string& variant, const std::string& shape, F fn) {
        if (check_only) return;
        const std::string name = op + "/" + variant + "/" + shape;
        if (name.find_first_of(",\n\r") != std::string::npos)
            throw std::invalid_argument("invalid CSV field " + name);
        cuops::NvtxRange range(name.c_str());
        cuops::detail::TimingEvent begin, end;
        {
            cuops::NvtxRange preparing("warmup");
            for (int i = 0; i < warmup; ++i) fn();
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        std::vector<float> us(samples);
        {
            cuops::NvtxRange measured("timed");
            for (float& t : us) {
                CUDA_CHECK(cudaEventRecord(begin.handle, stream));
                for (int j = 0; j < repeats; ++j) fn();
                CUDA_CHECK(cudaEventRecord(end.handle, stream));
                CUDA_CHECK(cudaEventSynchronize(end.handle));
                CUDA_CHECK(cudaEventElapsedTime(&t, begin.handle, end.handle));
                t *= 1000.0f / repeats;
            }
        }
        std::sort(us.begin(), us.end());
        std::string gpu(device.name);
        std::replace(gpu.begin(), gpu.end(), ',', ' ');
        std::printf("%s,%d%d,%d,%d,%s,%s,%s,%d,%d,%d,%.5f,%.5f,%.5f\n",
            gpu.c_str(), device.major, device.minor, runtime, driver,
            op.c_str(), variant.c_str(), shape.c_str(), warmup, repeats, samples,
            us.front(), (us[(samples-1)/2] + us[samples/2])*0.5f, us[(9*samples-1)/10]);
        std::fflush(stdout);
    }
};

template<class F>
int run(int argc, char** argv, F cases) {
    try {
        bool quick = false, check_only = false;
        std::string path;
        int warmup = 0, repeats = 0, samples = 0;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--help") {
                std::puts("Options: [--config FILE] [--quick] [--check-only] [--warmup N] [--repeats N] [--samples N]");
                return 0;
            }
            if (arg == "--config") {
                if (++i == argc || !argv[i][0]) throw std::invalid_argument("--config needs a path");
                path = argv[i];
                continue;
            }
            if (arg == "--quick") { quick = true; continue; }
            if (arg == "--check-only") { check_only = true; continue; }
            int* value = arg == "--warmup" ? &warmup : arg == "--repeats" ? &repeats :
                         arg == "--samples" ? &samples : nullptr;
            if (!value || ++i == argc) throw std::invalid_argument("bad option: " + arg);
            std::string str = argv[i];
            size_t end;
            *value = std::stoi(str, &end);
            if (end != str.size() || *value < 1 || *value > 100000)
                throw std::invalid_argument("expected a count in [1,100000]");
        }
        const auto config = load_settings(path);
        Suite b(config, quick);
        b.check_only = check_only;
        if (warmup) b.warmup = warmup;
        if (repeats) b.repeats = repeats;
        if (samples) b.samples = samples;
        if (!check_only)
            std::puts("gpu,sm,runtime,driver,op,variant,shape,warmup,repeats,samples,min_us,median_us,p90_us");
        cases(b, config.quick);
        if (!quick) cases(b, config.extra);
        CUDA_CHECK(cudaStreamSynchronize(b.stream));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
}  // namespace cuops::bench
