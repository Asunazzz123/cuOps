#pragma once

#include "cuops/quant_ref.hpp"

#include <vector>

namespace cuops::tf::fp4 {

// Compact teaching layout, NOT the swizzled scale layout used by CUTLASS
// collective kernels. For each row, words contain 8 consecutive E2M1 codes
// (low nibble first), and scale words contain 4 consecutive UE4M3 bytes.
// One scale applies to 16 K values. The tensor-wide multiplier is fixed at 1.
using Word = std::uint32_t;
struct Operand {
    std::vector<Word> data;
    std::vector<Word> scales;
};

inline void validate(int m, int n, int k) {
    if (m < 1 || n < 1 || k < 1 || m % 16 || n % 8 || k % 64)
        throw std::invalid_argument("FP4 MMA requires positive M%16=N%8=K%64=0");
}

// Offline host calibration. Use the representable scale for the second
// rounding step. Above 448*6 the fixed global scale causes saturation.
inline Operand pack(const std::vector<float>& input, int rows, int k) {
    if (rows <= 0 || k <= 0 || k % 64 || input.size() != std::size_t(rows) * k)
        throw std::invalid_argument("FP4 rows need a positive multiple of 64 values");
    Operand out;
    out.data.resize(input.size() / 8);
    out.scales.resize(input.size() / 64);
    for (std::size_t block = 0; block < input.size() / 16; ++block) {
        const float* x = input.data() + block * 16;
        float amax = 0;
        for (int i = 0; i < 16; ++i) {
            if (!std::isfinite(x[i])) throw std::invalid_argument("FP4 requires finite inputs");
            amax = std::max(amax, std::abs(x[i]));
        }
        const float raw = amax == 0 ? 1.f : std::max(amax / 6.f, 1.f / 512);
        const unsigned s = ref::codec::encode(raw, Quant::FP8);
        const float scale = ref::codec::decode(s, Quant::FP8);
        out.scales[block / 4] |= s << (8 * (block % 4));
        for (int i = 0; i < 16; ++i) {
            const unsigned code = ref::codec::encode(x[i] / scale, Quant::FP4);
            out.data[2 * block + i / 8] |= code << (4 * (i % 8));
        }
    }
    return out;
}

// Direct scalar indexing is independent of the warp's fragment ownership.
inline std::vector<float> unpack(const Operand& a) {
    if (a.data.size() != a.scales.size() * 8)
        throw std::invalid_argument("mismatched FP4 payload and scales");
    std::vector<float> values(a.data.size() * 8);
    for (std::size_t i = 0; i < values.size(); ++i) {
        const unsigned s = (a.scales[i / 64] >> (8 * ((i / 16) % 4))) & 255u;
        if (s > 126) throw std::invalid_argument("invalid UE4M3 scale");
        const unsigned q = (a.data[i / 8] >> (4 * (i % 8))) & 15u;
        values[i] = ref::codec::decode(q, Quant::FP4) * ref::codec::decode(s, Quant::FP8);
    }
    return values;
}

#if defined(__CUDACC__)
#define CUOPS_FP4_HD __host__ __device__
#else
#define CUOPS_FP4_HD
#endif

// PTX ISA 8.7 sections 9.7.14.3 and 9.7.14.5.11, and CUTLASS 4.2.1
// cute/atom/mma_traits_sm120.hpp (SM120_16x8x64_TN_VS). Rows refer to the
// row-major X and W buffers, so a W row is one column of B = transpose(W).
struct Lane {
    int id;

    CUOPS_FP4_HD int x_row(int reg) const { return id / 4 + 8 * (reg % 2); }
    CUOPS_FP4_HD int x_word(int reg) const { return id % 4 + 4 * (reg / 2); }
    CUOPS_FP4_HD int w_row() const { return id / 4; }
    CUOPS_FP4_HD int w_word(int reg) const { return id % 4 + 4 * reg; }
    CUOPS_FP4_HD int y_row(int reg) const { return id / 4 + 8 * (reg / 2); }
    CUOPS_FP4_HD int y_col(int reg) const { return 2 * (id % 4) + reg % 2; }

    // With both thread-id selectors zero, lanes 0/1 within a quad supply
    // X scales for rows q/q+8. Lane 0 supplies W scales for column q.
    CUOPS_FP4_HD int x_scale_row() const { return id / 4 + 8 * (id % 2); }
    CUOPS_FP4_HD int w_scale_row() const { return id / 4; }
};
#undef CUOPS_FP4_HD

}  // namespace cuops::tf::fp4
