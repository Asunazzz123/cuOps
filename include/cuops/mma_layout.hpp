#pragma once

#include "cuops/quant_format.hpp"

#if defined(__CUDACC__)
#define CUOPS_MMA_HD __host__ __device__
#else
#define CUOPS_MMA_HD
#endif

namespace cuops::tf::mma_layout {

// PTX ISA, "Matrix Fragments for mma.m16n8k32". The i argument counts
// individual elements in a lane, starting at the low byte of register 0.
// A[16,32], B[32,8] and C[16,8]. W[N,K] stores B in column-major order.
struct Coord { int row, col; };

CUOPS_MMA_HD constexpr Coord a(int lane, int i) {
    return {lane / 4 + 8 * ((i / 4) % 2), 4 * (lane % 4) + i % 4 + 16 * (i / 8)};
}

CUOPS_MMA_HD constexpr Coord b(int lane, int i) {
    return {4 * (lane % 4) + i % 4 + 16 * (i / 4), lane / 4};
}

CUOPS_MMA_HD constexpr Coord c(int lane, int i) {
    return {lane / 4 + 8 * (i / 2), 2 * (lane % 4) + i % 2};
}

// The fragment offsets a(lane, 4*i).col and b(lane, 4*i).row are multiples
// of four. A full K panel keeps that alignment across every row and panel.
inline bool can_load_words(const std::uint8_t* x, const std::uint8_t* w, int m, int n, int k) {
    return m % 16 == 0 && n % 8 == 0 && k % 32 == 0 &&
           ((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(w)) & 3u) == 0;
}

// Pack four neighboring K entries. Partial tiles and unaligned rows are legal.
CUOPS_MMA_HD inline unsigned pack4(const std::uint8_t* data, int rows, int k,
                                   int row, int col) {
    unsigned word = 0;
    if (row >= rows || col >= k) return word;
    const auto* p = data + std::size_t(row) * k + col;
    for (int j = 0; j < 4; ++j)
        if (col + j < k) word |= unsigned(p[j]) << (8 * j);
    return word;
}

inline void validate(const std::uint8_t* x, const float* xs, const std::uint8_t* w,
                     const float* ws, void* y, int m, int n, int k, Quant fmt) {
    if (fmt == Quant::Int8) {
        // K * (-128)^2 must fit in an INT32 accumulator. One group per row.
        quant_detail::validate_w8a8(m, n, k, k, x, xs, w, ws, y);
    } else if (fmt == Quant::FP8) {
        quant_detail::validate(m, n, k, k, {x, xs, w, ws, y});
        if (y == x || y == xs || y == w || y == ws)
            throw std::invalid_argument("MMA needs a separate output");
    } else {
        throw std::invalid_argument("m16n8k32 requires Int8 or FP8");
    }
}

}  // namespace cuops::tf::mma_layout

#undef CUOPS_MMA_HD
