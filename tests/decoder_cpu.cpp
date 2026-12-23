#include "model_fixture.hpp"
#include <cstdio>

using namespace cuops::tf;

static void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

int main() {
    const Config c{2, 8, 4, 2, 6, 37, 19, 2};
    require(c.cache_size() == 2 * 2 * 2 * 8 * 12, "cache sizing");
    require(c.workspace_size(5) == 2 * 5 * (4 * 24 + 2 * 12 + 2 * 37), "workspace sizing");
    for (auto [seq, offset] : {std::pair{0, 0}, {1, -1}, {4, 5}, {1, INT_MAX}}) {
        try { c.validate(seq, offset); throw std::runtime_error("invalid chunk accepted"); }
        catch (const std::invalid_argument&) {}
    }
    // A scalar oracle: zero all residual updates, project normalized embeddings.
    const Config one{1, 1, 1, 1, 2, 3, 2, 1, .5f};
    auto simple = fixture::weights(one);
    simple.embedding = {0, 0, 2, 0};
    simple.final_norm = {1, 1};
    simple.lm_head = {1, 2, -1, 3};
    simple.layers[0].o.assign(4, 0);
    simple.layers[0].down.assign(6, 0);
    const auto exact = ref::decoder(one, simple, {1}, 1);
    require(std::abs(exact[0] - 2 / std::sqrt(2.5)) < 1.e-6 && exact[1] == -exact[0], "oracle");

    std::vector<int> tokens{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
    const auto dense = fixture::weights(c);
    auto verify = [&](const ref::HostModel& w) {
        const auto full = ref::decoder(c, w, tokens, 7);
        for (float a : full) require(std::isfinite(a), "non-finite logit");
        for (int s = 1; s <= 7; ++s) {
            const auto prefix = fixture::chunk(tokens, c.batch, 1, 0, s);
            require(ref::decoder(c, w, prefix, s) == fixture::chunk(full, c.batch, c.vocab, 0, s),
                    "causal mask changed earlier logits");
        }
        auto changed = tokens;
        changed[0] = 18;
        const auto other = ref::decoder(c, w, changed, 7);
        require(std::equal(full.begin() + full.size()/2, full.end(), other.begin() + full.size()/2),
                "batches leaked");
        require(!std::equal(full.begin() + c.vocab, full.begin() + 2*c.vocab,
                            other.begin() + c.vocab), "attention did not depend on history");
        return full;
    };
    const auto baseline = verify(dense);
    for (auto q : {Quant::Int8, Quant::Int4, Quant::FP8, Quant::FP4}) {
        auto packed = dense;
        fixture::quantize_model(c, packed, 9, q);
        require(verify(packed) != baseline, "quantization had no effect");
    }
    std::puts("PASS decoder: analytic oracle, 2 batches, 2 layers, all prefixes, 5 formats");
}
