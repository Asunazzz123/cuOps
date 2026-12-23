#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>

namespace cuops::tf {

// A row has ceil(K/group) FP32 scales. Its quantized payload always starts on a
// byte boundary. Low nibble first, unused high nibble zero. Integer codes are
// two's complement, symmetric with no zero point (-128 and -8 are unused).
// FP8 = E4M3FN, FP4 = E2M1. These group scales are NOT an NVFP4 or MX layout.
enum class Quant { Int8, Int4, FP8, FP4 };

namespace quant_detail {

inline int values_per_byte(Quant fmt) {
    switch (fmt) {
        case Quant::Int8:
        case Quant::FP8: return 1;
        case Quant::Int4:
        case Quant::FP4: return 2;
    }
    throw std::invalid_argument("unknown quantization format");
}

inline void validate(int m, int n, int k, int group, std::initializer_list<const void*> buffers) {
    if (m < 1 || n < 1 || k < 1 || group < 1)
        throw std::invalid_argument("quantization dimensions and group size must be positive");
    for (const void* p : buffers)
        if (!p) throw std::invalid_argument("null quantization buffer");
}

inline void validate_w8a8(int m, int n, int k, int group, const std::uint8_t* x,
                          const float* xs, const std::uint8_t* w, const float* ws, void* y) {
    validate(m, n, k, group, {x, xs, w, ws, y});
    if (std::min(group, k) > 131071)
        throw std::invalid_argument("W8A8 group too large for INT32");
    if (y == x || y == xs || y == w || y == ws)
        throw std::invalid_argument("W8A8 needs a separate output");
}

}  // namespace quant_detail

inline std::size_t quant_bytes(Quant fmt, int n, int k) {
    quant_detail::validate(1, n, k, 1, {});
    return std::size_t(n) * (1 + (k - 1) / quant_detail::values_per_byte(fmt));
}

inline std::size_t quant_scales(int n, int k, int group) {
    quant_detail::validate(1, n, k, group, {});
    return std::size_t(n) * (1 + (k - 1) / group);
}

namespace quant_detail {
inline float limit(Quant fmt) {
    switch (fmt) {
        case Quant::Int8: return 127;
        case Quant::Int4: return 7;
        case Quant::FP8: return 448;
        case Quant::FP4: return 6;
    }
    throw std::invalid_argument("unknown quantization format");
}
}  // namespace quant_detail

}  // namespace cuops::tf
