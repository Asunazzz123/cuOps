#pragma once

#include "attention_ref.hpp"
#include "linear_ref.hpp"
#include "model.hpp"
#include "pointwise_ref.hpp"

namespace cuops::tf::ref {

using Floats = std::vector<float>;
using HostModel = Model<Floats, Floats>;

// Independent, allocation-heavy reference. Recompute the whole prefix with
// ordinary FP32 intermediates: no shared decoder workspace, fusion or KV cache.
inline Floats decoder(const Config& c, const HostModel& model, const std::vector<int>& ids, int seq) {
    c.validate(seq);
    const int m = c.batch * seq, h = c.hidden();
    if (ids.size() != std::size_t(m) || model.layers.size() != std::size_t(c.depth) ||
        model.embedding.size() != std::size_t(c.vocab) * h)
        throw std::invalid_argument("decoder reference shape mismatch");

    Floats x(std::size_t(m) * h), a(x.size()), normalized(x.size());
    embedding(ids.data(), model.embedding.data(), x.data(), m, h, c.vocab);
    auto project = [&](const Floats& input, const Floats& weights, int n) {
        const auto k = input.size() / m;
        if (weights.size() != k * n) throw std::invalid_argument("wrong projection shape");
        Floats out(std::size_t(m) * n);
        linear(input.data(), weights.data(), out.data(), m, n, int(k));
        return out;
    };
    auto rms = [&](const Floats& gamma) {
        if (gamma.size() != std::size_t(h)) throw std::invalid_argument("wrong norm shape");
        norm(x.data(), gamma.data(), nullptr, normalized.data(), m, h, c.epsilon);
    };
    auto skip = [&](const Floats& delta) {
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += delta[i];
    };
    for (const auto& w : model.layers) {
        rms(w.attn_norm);
        auto q = project(normalized, w.q, h);
        auto k = project(normalized, w.k, c.kv());
        auto v = project(normalized, w.v, c.kv());
        rope(q.data(), k.data(), c.batch, seq, c.heads, c.kv_heads, c.dim, 0, c.theta);
        attention(q.data(), k.data(), v.data(), a.data(), c.batch, seq, seq,
                  c.heads, c.kv_heads, c.dim, true);
        skip(project(a, w.o, h));
        rms(w.ffn_norm);
        auto gate = project(normalized, w.gate, c.ffn);
        auto up = project(normalized, w.up, c.ffn);
        swiglu(gate.data(), up.data(), gate.data(), gate.size());
        skip(project(gate, w.down, h));
    }
    rms(model.final_norm);
    return project(normalized, model.lm_head, c.vocab);
}
}  // namespace cuops::tf::ref
