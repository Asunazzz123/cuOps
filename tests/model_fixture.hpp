#pragma once

#include "cuops/decoder_ref.hpp"
#include "cuops/quant_ref.hpp"

#include <random>

namespace fixture {
using namespace cuops::tf;
using ref::Floats;

// Dyadic values representable in FP16 make host and device inputs identical.
inline ref::HostModel weights(const Config& c) {
    c.validate(1);
    std::mt19937 gen(17);
    auto make = [&](std::size_t n, float gain, float shift = 0.f) {
        Floats v(n);
        for (float& a : v) a = (int(gen() % 257) - 128) * gain / 128 + shift;
        return v;
    };
    const int h = c.hidden();
    auto matrix = [&](int n, int k) {
        const float gain = std::exp2(std::floor(-0.5f * std::log2(float(k))));
        return make(std::size_t(n) * k, gain);
    };
    auto norm = [&] { return make(h, .125f, 1.f); };
    ref::HostModel model;
    model.embedding = make(std::size_t(c.vocab) * h, .5f);
    model.final_norm = norm();
    model.lm_head = matrix(c.vocab, h);
    for (int i = 0; i < c.depth; ++i)
        model.layers.push_back({norm(), norm(), matrix(h, h), matrix(c.kv(), h),
            matrix(c.kv(), h), matrix(h, h), matrix(c.ffn, h), matrix(c.ffn, h), matrix(h, c.ffn)});
    return model;
}

inline void round_trip(Floats& w, int k, int group, Quant format) {
    const int n = int(w.size() / k);
    std::vector<std::uint8_t> codes(quant_bytes(format, n, k));
    Floats scales(quant_scales(n, k, group));
    ref::quantize(w.data(), codes.data(), scales.data(), n, k, group, format);
    ref::dequantize(codes.data(), scales.data(), w.data(), n, k, group, format);
}

inline void quantize_model(const Config& c, ref::HostModel& w, int group, Quant format) {
    for (auto& l : w.layers) {
        for (auto* mat : {&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up})
            round_trip(*mat, c.hidden(), group, format);
        round_trip(l.down, c.ffn, group, format);
    }
    round_trip(w.lm_head, c.hidden(), group, format);
}

template<class T>
std::vector<T> chunk(const std::vector<T>& all, int batch, int width, int start, int count) {
    const auto stride = all.size() / batch;
    std::vector<T> v;
    for (int b = 0; b < batch; ++b) {
        const auto from = all.begin() + b * stride + start * width;
        v.insert(v.end(), from, from + count * width);
    }
    return v;
}
}  // namespace fixture
