#pragma once

#include "cuops/quant_format.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#if CUDART_VERSION >= 12080
#include <cuda_fp4.h>
#endif

namespace cuops::tf::quant_detail {

using Byte = std::uint8_t;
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

template <Quant Q>
__device__ inline half unpack(unsigned byte, int col, const float* row_scales, int group) {
    const unsigned code = pack<Q> == 1 ? byte : ((byte >> (4 * (col % 2))) & 15u);
    return __float2half_rn(decode<Q>(code) * row_scales[col / group]);
}

}  // namespace cuops::tf::quant_detail
