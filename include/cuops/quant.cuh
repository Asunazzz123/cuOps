#pragma once

#include "cuda_check.cuh"
#include "cuops/quant_ref.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#if CUDART_VERSION >= 12080
#include <cuda_fp4.h>
#endif

#include <type_traits>

namespace cuops::tf {
namespace quant_detail {

using Byte = std::uint8_t;
constexpr int threads = 128;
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

template <Quant Q>
constexpr int pack = (Q == Quant::Int4 || Q == Quant::FP4) ? 2 : 1;

// CUDA's conversion routines select instructions or software for the target.
// The arithmetic in quant_linear is FP32 FMA, not FP4/FP8 Tensor Core MMA.
template <Quant Q>
__device__ inline unsigned encode(float value) {
    if constexpr (Q == Quant::Int8) return unsigned(__float2int_rn(value)) & 255u;
    if constexpr (Q == Quant::Int4) return unsigned(__float2int_rn(value)) & 15u;
    if constexpr (Q == Quant::FP8)
        return __nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3);
#if CUDART_VERSION >= 12080
    return __nv_cvt_float_to_fp4(value, __NV_E2M1, cudaRoundNearest);
#else
    // E2M1 levels {0, .5, 1, 1.5, 2, 3, 4, 6}. Alternate strict and
    // inclusive comparisons at each midpoint for round-to-nearest-even.
    const float v = fabsf(value);
    const unsigned code = (v > .25f) + (v >= .75f) + (v > 1.25f) + (v >= 1.75f)
                        + (v > 2.5f) + (v >= 3.5f) + (v > 5.f);
    return code | ((__float_as_uint(value) >> 28) & 8u);
#endif
}

template <Quant Q>
__device__ inline float decode(unsigned code) {
    if constexpr (Q == Quant::Int8) return float(int(code ^ 128u) - 128);
    if constexpr (Q == Quant::Int4) return float(int(code ^ 8u) - 8);
    if constexpr (Q == Quant::FP8)
        return __half2float(static_cast<half>(__nv_cvt_fp8_to_halfraw(Byte(code), __NV_E4M3)));
#if CUDART_VERSION >= 12080
    return __half2float(static_cast<half>(__nv_cvt_fp4_to_halfraw(Byte(code), __NV_E2M1)));
#else
    const int q = int(code & 7u);
    const float mag = q <= 4 ? q * .5f : (q == 7 ? 6.f : float(q - 2));
    return (code & 8u) ? -mag : mag;
#endif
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
__device__ inline half unpack(unsigned byte, int col, const float* row_scales, int group) {
    const unsigned code = pack<Q> == 1 ? byte : ((byte >> (4 * (col % 2))) & 15u);
    return __float2half_rn(decode<Q>(code) * row_scales[col / group]);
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
inline void quantize(const half* w, std::uint8_t* packed, float* scales, int n, int k,
                     int group, Quant fmt, cudaStream_t stream) {
    namespace q = quant_detail;
    q::validate(1, n, k, group, {w, packed, scales});
    const auto l = q::layout(fmt, k, group);
    q::scale_kernel<<<q::grid(n * l.groups, q::warps), q::threads, 0, stream>>>(
        w, scales, n * l.groups, l, ref::codec::limit(fmt));
    CUDA_CHECK(cudaGetLastError());
    q::dispatch(fmt, [&](auto tag) {
        q::pack_kernel<decltype(tag)::value>
            <<<q::grid(n * l.stride, q::threads), q::threads, 0, stream>>>(
                w, packed, scales, n * l.stride, l);
    });
    CUDA_CHECK(cudaGetLastError());
}

inline void dequantize(const std::uint8_t* packed, const float* scales, half* w,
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
inline void quant_linear(const half* x, const std::uint8_t* packed, const float* scales,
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
inline void w8a8_linear(const std::uint8_t* x, const float* xs, const std::uint8_t* w,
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
