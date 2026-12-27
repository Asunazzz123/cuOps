#include "bench.cuh"

#include <type_traits>

namespace {
using cuops::bench::Buffer;
using Address = unsigned long long;

constexpr int lanes = 32;
constexpr int rows = 31;
constexpr int short_chain = 16, long_chain = 48;
constexpr int repeats = 128;
constexpr int samples = 51;

struct Sample {
    unsigned long long cycles, wall_cycles, wall_ns;
    Address last;
};

// Each lane follows its own ring. Adjacent lanes read adjacent elements.
template<class T>
__global__ void init_ring(T* ring) {
    int i = blockIdx.x * lanes + threadIdx.x;
    Address next = reinterpret_cast<Address>(ring + (i + lanes) % (rows * lanes));
    float lo = __uint_as_float(static_cast<unsigned>(next));
    if constexpr (std::is_same_v<T, float>) ring[i] = lo;
    else ring[i] = make_float4(lo, __uint_as_float(next >> 32), 1.f, 2.f);
}

template<class T, bool bypass_l1>
__device__ __forceinline__ Address step(Address addr, float2& payload) {
    auto p = reinterpret_cast<const T*>(addr);
    // Use the load result directly as the next address, without index arithmetic.
    if constexpr (std::is_same_v<T, float>) {
        float x;
        if constexpr (bypass_l1)
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(x) : "l"(p));
        else
            asm volatile("ld.global.ca.f32 %0, [%1];" : "=f"(x) : "l"(p));
        return (addr & 0xffffffff00000000ULL) | __float_as_uint(x);
    } else {
        float4 v;
        if constexpr (bypass_l1)
            asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
        else
            asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
        payload = make_float2(v.z, v.w);
        return (Address(__float_as_uint(v.y)) << 32) | __float_as_uint(v.x);
    }
}

__device__ __forceinline__ unsigned long long timer_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

template<class T, bool bypass_l1, int batch>
__global__ void measure(const T* ring, Sample* out) {
    Address start = reinterpret_cast<Address>(ring + threadIdx.x);
    Address p = start;
    float2 unused;
    for (int i = 0; i < rows; ++i) p = step<T, bypass_l1>(p, unused);
    if (p != start) return;

    // Calibrate cycles to ns over the whole sample; the global timer is coarse.
    auto t0 = timer_ns();
    auto c0 = clock64();
    unsigned long long cycles = 0;
    #pragma unroll 1
    for (int i = 0; i < repeats; ++i) {
        float2 payload[batch];
        auto begin = clock64();
        #pragma unroll
        for (int j = 0; j < batch; ++j) p = step<T, bypass_l1>(p, payload[j]);
        // Consume the last result before reading the clock.
        if (p == 0) return;
        auto end = clock64();
        cycles += end - begin;

        if constexpr (std::is_same_v<T, float4>) {
            // Keep all 128 bits live. The seed delays the checksum until after timing.
            float seed = float(end & 0xffff);
            float check = seed;
            #pragma unroll
            for (int j = 0; j < batch; ++j)
                check = fmaf(payload[j].x, payload[j].y, check);
            if (check != seed + 2.f * batch) return;
        }
    }
    unsigned long long elapsed = clock64() - c0;
    out[threadIdx.x] = {cycles, elapsed, timer_ns() - t0, p};
}

template<class T, bool bypass_l1>
void run(int active) {
    Buffer<T> ring(rows * lanes);
    auto base = reinterpret_cast<Address>(ring.data());
    // The scalar ring stores only the low 32 bits of each device pointer.
    if ((base >> 32) != ((base + ring.size() * sizeof(T) - 1) >> 32))
        throw std::runtime_error("ring crosses a 4 GiB boundary");
    init_ring<<<rows, lanes>>>(ring.data());
    CUDA_CHECK(cudaGetLastError());

    constexpr int warmup = 5;
    Buffer<Sample> results((samples + warmup) * 2 * active);
    CUDA_CHECK(cudaMemset(results.data(), 0, results.size() * sizeof(Sample)));
    for (int i = 0; i < samples + warmup; ++i) {
        auto out = results.data() + i * 2 * active;
        measure<T, bypass_l1, short_chain><<<1, active>>>(ring.data(), out);
        CUDA_CHECK(cudaGetLastError());
        measure<T, bypass_l1, long_chain><<<1, active>>>(ring.data(), out + active);
        CUDA_CHECK(cudaGetLastError());
    }
    auto data = results.download(nullptr);
    std::vector<double> cycles, ns;
    for (int i = 0; i < samples + warmup; ++i) {
        auto pair = data.data() + i * 2 * active;
        for (int j = 0; j < 2 * active; ++j) {
            const auto& s = pair[j];
            int steps = repeats * (j < active ? short_chain : long_chain);
            auto expected = base + ((steps % rows) * lanes + j % active) * sizeof(T);
            if (s.last != expected || !s.cycles || s.cycles > s.wall_cycles || !s.wall_ns)
                throw std::runtime_error("invalid load chain or timing");
        }
        if (i < warmup) continue;

        // Use lane 0 once per warp. Differencing cancels fixed timer/branch costs.
        const auto& a = pair[0];
        const auto& b = pair[active];
        constexpr int extra = repeats * (long_chain - short_chain);
        cycles.push_back((double(b.cycles) - double(a.cycles)) / extra);
        ns.push_back(cycles.back() * (a.wall_ns + b.wall_ns) / (a.wall_cycles + b.wall_cycles));
    }
    std::sort(cycles.begin(), cycles.end());
    std::sort(ns.begin(), ns.end());
    if (cycles[samples / 2] <= 0) throw std::runtime_error("invalid latency estimate");
    std::printf("%s,%d,%s,%zu,%.3f,%.3f,%.3f,%.3f\n", bypass_l1 ? "cg" : "ca",
                active, sizeof(T) == 4 ? "float" : "float4", sizeof(T) * active,
                cycles[samples / 10], cycles[samples / 2], cycles[9 * samples / 10],
                ns[samples / 2]);
}
}  // namespace

int main() try {
    int id;
    cudaDeviceProp gpu{};
    CUDA_CHECK(cudaGetDevice(&id));
    CUDA_CHECK(cudaGetDeviceProperties(&gpu, id));
    std::fprintf(stderr, "%s sm_%d%d, %d x (%d vs %d) dependent loads, %d pairs\n",
                 gpu.name, gpu.major, gpu.minor, repeats, short_chain, long_chain, samples);
    std::puts("cache,active_lanes,type,bytes_per_instruction,p10_cycles,median_cycles,p90_cycles,median_ns");
    for (int active : {1, lanes}) {
        run<float, false>(active);
        run<float4, false>(active);
        run<float, true>(active);
        run<float4, true>(active);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
