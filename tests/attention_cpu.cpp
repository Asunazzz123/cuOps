#include "cuops/attention_ref.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace ref = cuops::tf::ref;

static void close(float got, float expected) {
    if (!(std::abs(got - expected) <= 1e-5f)) {
        throw std::runtime_error("expected " + std::to_string(expected) +
                                 ", got " + std::to_string(got));
    }
}

template <class F>
static void invalid(F fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid shape accepted");
}

static void test_softmax_and_rope() {
    const float mask = -std::numeric_limits<float>::infinity();
    float scores[]{10000, 10001, mask, mask, mask, mask};
    ref::softmax(scores, 2, 3);
    close(scores[0], 1 / (1 + std::exp(1.0f)));
    close(scores[0] + scores[1], 1);
    for (int j = 2; j < 6; ++j) close(scores[j], 0);

    float q[]{1, 0, 0, 1, 1, 0, 1, 0}, k[]{0, 1, 1, 0};
    ref::rope(q, k, 1, 1, 2, 1, 4, 1, 100.0f);
    close(q[0], std::cos(1.0f));
    close(q[1], std::sin(1.0f));
    close(q[2], -std::sin(0.1f));
    close(q[7], std::sin(0.1f));
    close(k[0], -std::sin(1.0f));
    close(k[2], std::cos(0.1f));
    invalid([&] { ref::rope(q, k, 1, 1, 2, 1, 3, 0, 100.0f); });
}

static void test_mask_and_grouping() {
    float q[8]{}, k[8]{}, v[]{1, 2, 3, 4, 5, 6, 7, 8}, out[8];
    ref::attention(q, k, v, out, 1, 2, 4, 4, 2, 1, true);
    const float expected[]{3, 3, 4, 4, 4, 4, 5, 5};
    for (int j = 0; j < 8; ++j) close(out[j], expected[j]);
    ref::attention(q, k, v, out, 1, 2, 4, 4, 2, 1, false);
    for (int j = 0; j < 8; ++j) close(out[j], expected[4 + j % 4]);

    q[0] = 2;
    k[0] = 1;
    ref::attention(q, k, v, out, 1, 1, 2, 1, 1, 4, true);
    close(out[0], 1 + 4 / (1 + std::exp(1.0f)));  // scores [2/sqrt(4), 0]
    invalid([&] { ref::attention(q, k, v, out, 1, 2, 4, 3, 2, 1, true); });
    invalid([&] { ref::attention(q, k, v, out, 1, 4, 2, 1, 1, 1, true); });
    invalid([&] { ref::attention(q, k, v, out, 1, 1, 4, 1, 1, 1, true, 3); });
    invalid([&] { ref::append_kv(q, k, v, out, 2, 3, 4, 1, 1, 2); });
}

// Chunked prefill and single-token decode must reproduce the full causal pass,
// including RoPE offsets and batch strides when the cache has spare capacity.
static void test_incremental() {
    constexpr int b = 2, n = 7, h = 4, kv = 2, d = 6, capacity = 11;
    std::vector<float> q(b * n * h * d), k(b * n * kv * d), v(k.size()), expected(q.size());
    for (std::size_t i = 0; i < q.size(); ++i) q[i] = float(std::sin(0.7 * i));
    for (std::size_t i = 0; i < k.size(); ++i) {
        k[i] = float(std::cos(0.23 * i));
        v[i] = float(std::sin(0.03 * i));
    }
    auto fq = q, fk = k;
    ref::rope(fq.data(), fk.data(), b, n, h, kv, d, 0, 10000);
    ref::attention(fq.data(), fk.data(), v.data(), expected.data(), b, n, n, h, kv, d, true);

    std::vector<float> ck(b * capacity * kv * d, 9.f), cv(ck);
    int offset = 0;
    for (int count : {3, 1, 3}) {
        auto slice = [&](const std::vector<float>& src, int width) {
            std::vector<float> chunk(b * count * width);
            for (int i = 0; i < b; ++i) {
                std::copy_n(src.data() + (i * n + offset) * width, count * width,
                            chunk.data() + i * count * width);
            }
            return chunk;
        };
        auto sq = slice(q, h * d), sk = slice(k, kv * d), sv = slice(v, kv * d);
        auto target = slice(expected, h * d);
        std::vector<float> out(target.size());
        ref::rope(sq.data(), sk.data(), b, count, h, kv, d, offset, 10000);
        ref::append_kv(sk.data(), sv.data(), ck.data(), cv.data(), b, count, capacity, kv, d, offset);
        offset += count;
        ref::attention(sq.data(), ck.data(), cv.data(), out.data(), b, count, offset,
                       h, kv, d, true, capacity);
        for (std::size_t i = 0; i < target.size(); ++i) close(out[i], target[i]);
    }
    close(ck.back(), 9.f);
    close(cv.back(), 9.f);
}

int main() {
    test_softmax_and_rope();
    test_mask_and_grouping();
    test_incremental();
    std::cout << "PASS attention CPU: softmax, RoPE, GQA, causal alignment and KV append\n";
}
