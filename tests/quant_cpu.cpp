#include "cuops/linear_ref.hpp"
#include "cuops/quant_ref.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
using namespace cuops::tf;
using ref::codec::decode;
using ref::codec::encode;

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

template <class F>
void must_reject(F call) {
    try { call(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid quantization request accepted");
}

void test_codes() {
    const float e2m1[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (unsigned i = 0; i < 8; ++i)
        require(decode(i, Quant::FP4) == e2m1[i], "E2M1 levels");
    require(decode(1, Quant::FP8) == 1.f / 512 && decode(0x38, Quant::FP8) == 1.f &&
            decode(0xfe, Quant::FP8) == -448 && std::isnan(decode(0x7f, Quant::FP8)) &&
            std::isnan(decode(0xff, Quant::FP8)), "E4M3FN landmarks");
    for (const Quant fmt : {Quant::FP8, Quant::FP4}) {
        const unsigned max_code = fmt == Quant::FP8 ? 126 : 7;
        const unsigned sign = fmt == Quant::FP8 ? 128 : 8;
        for (unsigned i = 0; i <= max_code; ++i) {
            const float x = decode(i, fmt);
            require(encode(x, fmt) == i && encode(-x, fmt) == (i | sign), "FP round trip");
            if (i == max_code) break;
            const float mid = (x + decode(i + 1, fmt)) * .5f;
            require(encode(mid, fmt) == i + (i & 1u) &&
                    encode(std::nextafter(mid, 0.f), fmt) == i &&
                    encode(std::nextafter(mid, 65504.f), fmt) == i + 1, "FP midpoint");
        }
        require(encode(65504.f, fmt) == max_code, "FP saturation");
    }
    for (const Quant fmt : {Quant::Int8, Quant::Int4}) {
        const int limit = int(ref::codec::limit(fmt));
        for (int i = -limit; i <= limit; ++i)
            require(decode(encode(float(i), fmt), fmt) == i, "integer round trip");
        require(decode(encode(-1.5f, fmt), fmt) == -2 &&
                decode(encode(.5f, fmt), fmt) == 0 &&
                decode(encode(1000, fmt), fmt) == limit, "integer rounding");
    }
    const float w[] = {-7, 7, 0, 7, -7, 7};
    std::uint8_t bytes[4]{};
    float scales[2]{};
    ref::quantize(w, bytes, scales, 2, 3, 3, Quant::Int4);
    require(bytes[0] == 0x79 && bytes[1] == 0 && bytes[2] == 0x97 && bytes[3] == 7,
            "INT4 row padding, sign or nibble order");
}

void test_matrix(Quant fmt, int k, int group) {
    constexpr int m = 3, n = 5;
    const auto stride = quant_bytes(fmt, 1, k);
    const auto groups = quant_scales(1, k, group);
    std::vector<float> w(n * k), x(m * k), scales(n * groups);
    std::vector<std::uint8_t> payload(n * stride, 0xff);
    // Zero first row and a nonzero row with a large outlier.
    for (int i = k; i < n * k; ++i) w[i] = float(std::sin(.37 * i));
    w[k] = 8.f;
    for (int i = 0; i < m * k; ++i) x[i] = float(std::cos(.63 * i));
    ref::quantize(w.data(), payload.data(), scales.data(), n, k, group, fmt);
    std::vector<float> decoded(n * k), y(m * n), expected(m * n);
    ref::dequantize(payload.data(), scales.data(), decoded.data(), n, k, group, fmt);
    for (int row = 0; row < n; ++row) {
        if (k % 2 && (fmt == Quant::Int4 || fmt == Quant::FP4))
            require(payload[(row + 1) * stride - 1] < 16, "nonzero padding");
        for (int col = 0; col < k; ++col) {
            const int i = row * k + col;
            const float scale = scales[row * groups + col / group];
            if (row == 0) require(scale == 1 && decoded[i] == 0, "zero group");
            const float half_gap = fmt == Quant::FP8 ? 16 : (fmt == Quant::FP4 ? 1 : .5f);
            require(std::abs(decoded[i] - w[i]) <= half_gap * scale + 1e-6f, "group error bound");
        }
    }
    ref::linear(x.data(), decoded.data(), expected.data(), m, n, k);
    ref::quant_linear(x.data(), payload.data(), scales.data(), y.data(), m, n, k, group, fmt);
    for (int i = 0; i < m * n; ++i)
        require(std::abs(y[i] - expected[i]) < 1e-4f, "fused linear reference");
    if (fmt != Quant::Int8) return;
    std::vector<std::uint8_t> a(m * k);
    std::vector<float> as(m * groups);
    ref::quantize(x.data(), a.data(), as.data(), m, k, group, fmt);
    ref::w8a8_linear(a.data(), as.data(), payload.data(), scales.data(), y.data(), m, n, k, group);
    ref::dequantize(a.data(), as.data(), x.data(), m, k, group, fmt);
    ref::linear(x.data(), decoded.data(), expected.data(), m, n, k);
    for (int i = 0; i < m * n; ++i)
        require(std::abs(y[i] - expected[i]) < 1e-5f, "W8A8 group scales");
}
}  // namespace

int main() {
    test_codes();
    for (const Quant fmt : {Quant::Int8, Quant::Int4, Quant::FP8, Quant::FP4})
        for (const int k : {1, 2, 7, 16, 31, 128, 257})
            for (const int group : {1, 3, 16, 64, 129, 512}) test_matrix(fmt, k, group);
    must_reject([] { quant_bytes(Quant::Int4, 0, 3); });
    must_reject([] { quant_scales(1, 3, 0); });
    must_reject([] { quant_bytes(static_cast<Quant>(99), 3, 4); });
    must_reject([] { ref::quantize(nullptr, nullptr, nullptr, 1, 1, 1, Quant::FP8); });
    must_reject([] {
        std::uint8_t p{};
        float s{}, y{};
        ref::w8a8_linear(&p, &s, &p, &s, &y, 1, 1, 131072, 131072);
    });
    std::puts("PASS quantization codes, 168 grouped matrices and W8A8");
}
