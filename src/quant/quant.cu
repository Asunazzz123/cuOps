#include "cuops/kernels.hpp"
#include "cuops/ops/quant.h"
#include "cuops/primitives/quant_codec.cuh"
#include "cuda_check.cuh"
#include <type_traits>

namespace cuops::tf {
namespace quant_detail {

constexpr int threads = kernels::quant_threads;
constexpr int warps = threads / 32;
constexpr unsigned full = 0xffffffffu;

struct Layout {
    int k;
    int group;
    std::size_t stride;  // payload bytes per row
    std::size_t groups;  // scales per row
};

inline Layout layout(Quant fmt, int k, int group) {
    return {k, group, quant_bytes(fmt, 1, k), quant_scales(1, k, group)};
}

inline int grid(std::size_t work, int per_block) {
    return int(std::min<std::size_t>(65535, 1 + (work - 1) / per_block));
}

template <class F>
inline void dispatch(Quant fmt, F launch) {
    switch (fmt) {
        case Quant::Int8: return launch(std::integral_constant<Quant, Quant::Int8>{});
        case Quant::Int4: return launch(std::integral_constant<Quant, Quant::Int4>{});
        case Quant::FP8:  return launch(std::integral_constant<Quant, Quant::FP8>{});
        case Quant::FP4:  return launch(std::integral_constant<Quant, Quant::FP4>{});
    }
    throw std::invalid_argument("unknown quantization format");
}

// One warp per (row, group). All-zero groups have scale 1 to avoid 0/0.
static __global__ void scale_kernel(const half* w, float* scales, std::size_t count,
                                    Layout l, float limit) {
    const int lane = threadIdx.x % 32;
    for (std::size_t i = blockIdx.x * warps + threadIdx.x / 32; i < count;
         i += gridDim.x * warps) {
        const std::size_t start = (i % l.groups) * l.group;
        const std::size_t end = start + min(l.group, l.k - int(start));
        const half* row = w + (i / l.groups) * l.k;
        float amax = 0;
        for (std::size_t j = start + lane; j < end; j += 32)
            amax = fmaxf(amax, fabsf(__half2float(row[j])));
        for (int delta = 16; delta; delta >>= 1)
            amax = fmaxf(amax, __shfl_down_sync(full, amax, delta));
        if (lane == 0) scales[i] = (amax == 0.f) ? 1.f : __fdiv_rn(amax, limit);
    }
}

// Each thread owns a byte, including the case where two nibbles use different
// scales. Assigning one writer per group would race for odd group sizes.
template <Quant Q>
__global__ void pack_kernel(const half* w, Byte* packed, const float* scales,
                            std::size_t count, Layout l) {
    for (std::size_t i = blockIdx.x * threads + threadIdx.x; i < count;
         i += gridDim.x * threads) {
        const std::size_t row = i / l.stride;
        const int base = int(i % l.stride) * pack<Q>;
        unsigned byte = 0;
        #pragma unroll
        for (int d = 0; d < pack<Q>; ++d) {
            const int col = base + d;
            if (col < l.k) {
                const float scale = scales[row * l.groups + col / l.group];
                const float v = __half2float(w[row * l.k + col]);
                byte |= encode<Q>(__fdiv_rn(v, scale)) << (4 * d);
            }
        }
        packed[i] = Byte(byte);
    }
}

template <Quant Q>
__global__ void unpack_kernel(const Byte* packed, const float* scales, half* w,
                              std::size_t count, Layout l) {
    for (std::size_t i = blockIdx.x * threads + threadIdx.x; i < count;
         i += gridDim.x * threads) {
        const std::size_t row = i / l.k;
        const int col = int(i % l.k);
        const Byte byte = packed[row * l.stride + col / pack<Q>];
        w[i] = unpack<Q>(byte, col, scales + row * l.groups, l.group);
    }
}

// A warp computes one output dot product. Decode in registers and reuse the
// same FP16 rounding as unpack_kernel, without writing a dense weight matrix.
// This is a decode-oriented baseline. Large M benefits from tiled weight reuse.
template <Quant Q>
__global__ void linear_kernel(const half* x, const Byte* packed, const float* scales,
                              half* y, std::size_t count, int n, Layout l) {
    const int lane = threadIdx.x % 32;
    for (std::size_t i = blockIdx.x * warps + threadIdx.x / 32; i < count;
         i += gridDim.x * warps) {
        const half* a = x + (i / n) * l.k;
        const Byte* w = packed + (i % n) * l.stride;
        const float* s = scales + (i % n) * l.groups;
        float sum = 0;
        for (std::size_t j = lane; j < l.stride; j += 32) {
            const Byte byte = w[j];
            #pragma unroll
            for (int d = 0; d < pack<Q>; ++d) {
                const int col = int(j) * pack<Q> + d;
                if (col < l.k) {
                    const float b = __half2float(unpack<Q>(byte, col, s, l.group));
                    sum = fmaf(__half2float(a[col]), b, sum);
                }
            }
        }
        for (int delta = 16; delta; delta >>= 1)
            sum += __shfl_down_sync(full, sum, delta);
        if (lane == 0) y[i] = __float2half_rn(sum);
    }
}

// Assemble signed bytes explicitly: rows and groups need no 4-byte alignment.
__device__ inline int load_four(const Byte* p, int count) {
    unsigned word = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        if (j < count) word |= unsigned(p[j]) << (8 * j);
    return int(word);
}

static __global__ void dp4a_kernel(const Byte* x, const float* xs, const Byte* w,
                                   const float* ws, half* y, std::size_t count, int n, Layout l) {
    const int lane = threadIdx.x % 32;
    for (std::size_t i = blockIdx.x * warps + threadIdx.x / 32; i < count;
         i += gridDim.x * warps) {
        const std::size_t row_x = i / n, row_w = i % n;
        float sum = 0;
        for (std::size_t g = 0; g < l.groups; ++g) {
            const std::size_t start = g * l.group;
            const std::size_t end = start + min(l.group, l.k - int(start));
            int dot = 0;
            for (std::size_t j = start + 4 * lane; j < end; j += 128) {
                const int tail = int(end - j);
                const int a = load_four(x + row_x * l.k + j, tail);
                const int b = load_four(w + row_w * l.k + j, tail);
                dot = __dp4a(a, b, dot);
            }
            for (int delta = 16; delta; delta >>= 1)
                dot += __shfl_down_sync(full, dot, delta);
            if (lane == 0) {
                const float scale = xs[row_x * l.groups + g] * ws[row_w * l.groups + g];
                sum = fmaf(float(dot), scale, sum);
            }
        }
        if (lane == 0) y[i] = __float2half_rn(sum);
    }
}

}  // namespace quant_detail

// All operations are asynchronous on stream. Supply distinct contiguous
// buffers. Inputs must be finite. Allocate payload and scale arrays using
// quant_bytes(fmt, n, k) and quant_scales(n, k, group), respectively.
void quantize(const half* w, std::uint8_t* packed, float* scales, int n, int k,
              int group, Quant fmt, cudaStream_t stream) {
    namespace q = quant_detail;
    q::validate(1, n, k, group, {w, packed, scales});
    const auto l = q::layout(fmt, k, group);
    q::scale_kernel<<<q::grid(n * l.groups, q::warps), q::threads, 0, stream>>>(
        w, scales, n * l.groups, l, q::limit(fmt));
    CUDA_CHECK(cudaGetLastError());
    q::dispatch(fmt, [&](auto tag) {
        q::pack_kernel<decltype(tag)::value>
            <<<q::grid(n * l.stride, q::threads), q::threads, 0, stream>>>(
                w, packed, scales, n * l.stride, l);
    });
    CUDA_CHECK(cudaGetLastError());
}

void dequantize(const std::uint8_t* packed, const float* scales, half* w,
                int n, int k, int group, Quant fmt, cudaStream_t stream) {
    namespace q = quant_detail;
    q::validate(1, n, k, group, {packed, scales, w});
    const auto l = q::layout(fmt, k, group);
    const auto count = std::size_t(n) * k;
    q::dispatch(fmt, [&](auto tag) {
        q::unpack_kernel<decltype(tag)::value>
            <<<q::grid(count, q::threads), q::threads, 0, stream>>>(packed, scales, w, count, l);
    });
    CUDA_CHECK(cudaGetLastError());
}

// X[M,K] times transpose(W[N,K]) -> Y[M,N]. W is prequantized.
void quant_linear(const half* x, const std::uint8_t* packed, const float* scales,
                  half* y, int m, int n, int k, int group, Quant fmt, cudaStream_t stream) {
    namespace q = quant_detail;
    q::validate(m, n, k, group, {x, packed, scales, y});
    if (x == y)
        throw std::invalid_argument("quant_linear needs a separate output");
    const auto l = q::layout(fmt, k, group);
    const auto count = std::size_t(m) * n;
    q::dispatch(fmt, [&](auto tag) {
        q::linear_kernel<decltype(tag)::value>
            <<<q::grid(count, q::warps), q::threads, 0, stream>>>(x, packed, scales, y, count, n, l);
    });
    CUDA_CHECK(cudaGetLastError());
}

// Quantize both X and W with Quant::Int8 and the same group size. The bound
// protects the signed INT32 accumulator even for byte -128.
void w8a8_linear(const std::uint8_t* x, const float* xs, const std::uint8_t* w,
                 const float* ws, half* y, int m, int n, int k, int group,
                 cudaStream_t stream) {
    namespace q = quant_detail;
    q::validate_w8a8(m, n, k, group, x, xs, w, ws, y);
    const auto count = std::size_t(m) * n;
    const auto l = q::layout(Quant::Int8, k, group);
    q::dp4a_kernel<<<q::grid(count, q::warps), q::threads, 0, stream>>>(
        x, xs, w, ws, y, count, n, l);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuops::tf
