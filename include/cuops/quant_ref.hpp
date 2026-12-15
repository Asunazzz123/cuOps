#pragma once

#include "quant_format.hpp"
#include <cmath>

namespace cuops::tf {
namespace ref {
namespace codec {
using quant_detail::limit;

inline float decode(unsigned code, Quant fmt) {
    if (fmt == Quant::Int8) return float(int(code ^ 128u) - 128);
    if (fmt == Quant::Int4) return float(int(code ^ 8u) - 8);
    if (fmt == Quant::FP8 && (code & 127u) == 127u) return std::nanf("");
    const int mbits = fmt == Quant::FP8 ? 3 : 1;
    const int bias = fmt == Quant::FP8 ? 7 : 1;
    const unsigned sign = fmt == Quant::FP8 ? 128 : 8;
    const int exponent = int(code & (sign - 1)) >> mbits;
    const int mantissa = int(code) & ((1 << mbits) - 1);
    const int significand = mantissa + (exponent ? (1 << mbits) : 0);
    const float value = std::ldexp(float(significand), std::max(exponent, 1) - bias - mbits);
    return (code & sign) ? -value : value;
}

// Search the two neighboring levels independently of the CUDA conversions.
// Both implementations saturate and round midpoint ties to even.
inline unsigned encode(float value, Quant fmt) {
    const float x = std::min(std::abs(value), limit(fmt));
    if (fmt == Quant::Int8 || fmt == Quant::Int4) {
        int q = int(x);
        const float frac = x - q;
        if (frac > 0.5f || (frac == 0.5f && (q & 1))) ++q;
        return unsigned(value < 0 ? -q : q) & (fmt == Quant::Int8 ? 255u : 15u);
    }
    unsigned lo = 0, hi = fmt == Quant::FP8 ? 126 : 7;
    while (hi - lo > 1) {
        const unsigned mid = (lo + hi) / 2;
        if (decode(mid, fmt) <= x) lo = mid;
        else hi = mid;
    }
    const float left = x - decode(lo, fmt), right = decode(hi, fmt) - x;
    const unsigned mag = (left < right || (left == right && !(lo & 1u))) ? lo : hi;
    return mag | (std::signbit(value) ? (fmt == Quant::FP8 ? 128u : 8u) : 0u);
}

inline float read(const std::uint8_t* bytes, const float* scales, int col, int group,
                  Quant fmt, int pack) {
    const unsigned byte = bytes[col / pack];
    const unsigned code = pack == 1 ? byte : ((byte >> ((col % 2) * 4)) & 15u);
    return decode(code, fmt) * scales[col / group];
}

}  // namespace codec

// Reference inputs are finite values in the FP16 range, represented in float.
inline void quantize(const float* w, std::uint8_t* packed, float* scales, int n, int k,
                     int group, Quant fmt) {
    quant_detail::validate(1, n, k, group, {w, packed, scales});
    const int pack = quant_detail::values_per_byte(fmt);
    const std::size_t stride = quant_bytes(fmt, 1, k);
    const std::size_t groups = quant_scales(1, k, group);
    std::fill_n(packed, std::size_t(n) * stride, std::uint8_t{0});
    for (int row = 0; row < n; ++row) {
        const float* weights = w + std::size_t(row) * k;
        for (std::size_t g = 0; g < groups; ++g) {
            const int start = int(g * group);
            const int end = start + std::min(group, k - start);
            float amax = 0;
            for (int j = start; j < end; ++j)
                amax = std::max(amax, std::abs(weights[j]));
            const float scale = amax == 0 ? 1.f : amax / codec::limit(fmt);
            scales[row * groups + g] = scale;
            for (int j = start; j < end; ++j) {
                const unsigned code = codec::encode(weights[j] / scale, fmt);
                packed[row * stride + j / pack] |= std::uint8_t(code << (4 * (j % pack)));
            }
        }
    }
}

inline void dequantize(const std::uint8_t* packed, const float* scales, float* w, int n,
                       int k, int group, Quant fmt) {
    quant_detail::validate(1, n, k, group, {packed, scales, w});
    const int pack = quant_detail::values_per_byte(fmt);
    const std::size_t stride = quant_bytes(fmt, 1, k);
    const std::size_t groups = quant_scales(1, k, group);
    for (int row = 0; row < n; ++row)
        for (int j = 0; j < k; ++j)
            w[std::size_t(row) * k + j] = codec::read(
                packed + row * stride, scales + row * groups, j, group, fmt, pack);
}

// Float reference keeps dequantized weights and outputs in FP32. The GPU
// rounds both to FP16 so its fused and separate paths have the same contract.
inline void quant_linear(const float* x, const std::uint8_t* packed, const float* scales,
                         float* y, int m, int n, int k, int group, Quant fmt) {
    quant_detail::validate(m, n, k, group, {x, packed, scales, y});
    if (x == y || scales == y)
        throw std::invalid_argument("quant_linear needs a separate output");
    const int pack = quant_detail::values_per_byte(fmt);
    const std::size_t stride = quant_bytes(fmt, 1, k);
    const std::size_t groups = quant_scales(1, k, group);
    for (int i = 0; i < m; ++i) {
        for (int row = 0; row < n; ++row) {
            float sum = 0;
            for (int j = 0; j < k; ++j) {
                const float w = codec::read(
                    packed + row * stride, scales + row * groups, j, group, fmt, pack);
                sum += x[std::size_t(i) * k + j] * w;
            }
            y[std::size_t(i) * n + row] = sum;
        }
    }
}

inline void w8a8_linear(const std::uint8_t* x, const float* xs, const std::uint8_t* w,
                        const float* ws, float* y, int m, int n, int k, int group) {
    quant_detail::validate_w8a8(m, n, k, group, x, xs, w, ws, y);
    const std::size_t groups = quant_scales(1, k, group);
    for (int i = 0; i < m; ++i) {
        for (int row = 0; row < n; ++row) {
            double sum = 0;
            for (std::size_t g = 0; g < groups; ++g) {
                const int start = int(g * group);
                const int end = start + std::min(group, k - start);
                int dot = 0;
                for (int j = start; j < end; ++j) {
                    const int a = int(x[std::size_t(i) * k + j] ^ 128u) - 128;
                    const int b = int(w[std::size_t(row) * k + j] ^ 128u) - 128;
                    dot += a * b;
                }
                sum += double(dot) * xs[i * groups + g] * ws[row * groups + g];
            }
            y[std::size_t(i) * n + row] = float(sum);
        }
    }
}

}  // namespace ref
}  // namespace cuops::tf
