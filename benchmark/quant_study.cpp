#include "../tests/model_fixture.hpp"
#include <cstdio>
#include <utility>

// CPU-only accuracy study: same dyadic weights and tokens as the decoder
// experiment, FP32 intermediate tensors, no timing or GPU simulation.
int main() {
    using namespace cuops::tf;
    const Config c{1, 160, 4, 2, 32, 256, 512, 2};
    const int h = c.hidden(), s = 129;
    std::vector<int> ids(s);
    for (int i = 0; i < s; ++i) ids[i] = (i * 13 + 7) % c.vocab;
    const auto original = fixture::weights(c);
    const auto reference = ref::decoder(c, original, ids, s);
    std::puts("format,group,payload_bytes,scale_bytes,fp16_weight_ratio,logits_relative_l2,top1_changes,tokens");
    for (const auto& format : {std::pair{Quant::Int8,"INT8"}, {Quant::Int4,"INT4"},
                            {Quant::FP8,"E4M3"}, {Quant::FP4,"E2M1"}}) {
        const auto fmt = format.first;
        for (int group : {16, 32, 64, 128}) {
            auto model = original;
            fixture::quantize_model(c, model, group, fmt);
            const auto logits = ref::decoder(c, model, ids, s);
            double diff = 0, energy = 0;
            for (std::size_t i = 0; i < logits.size(); ++i) {
                const double d = double(reference[i]) - logits[i];
                diff += d * d;
                energy += double(reference[i]) * reference[i];
            }
            if (!std::isfinite(diff) || !(energy > 0)) return 1;
            int changed = 0;
            for (int t = 0; t < s; ++t) {
                auto top = [&](const auto& values) {
                    auto begin = values.begin() + t * c.vocab;
                    return std::max_element(begin, begin + c.vocab) - begin;
                };
                changed += top(logits) != top(reference);
            }
            // All projections, including LM head. Embedding and norm stay dense.
            std::size_t payload = 0, scales = 0, baseline = 0;
            auto count = [&](int rows, int cols) {
                payload += quant_bytes(fmt, rows, cols);
                scales += 4 * quant_scales(rows, cols, group);
                baseline += 2 * std::size_t(rows) * cols;
            };
            for (int i = 0; i < c.depth; ++i) {
                count(2*h + 2*c.kv() + 2*c.ffn, h);
                count(h, c.ffn);
            }
            count(c.vocab, h);
            std::printf("%s,%d,%zu,%zu,%.6f,%.8f,%d,%d\n", format.second, group, payload, scales,
                        double(baseline) / (payload + scales), std::sqrt(diff / energy), changed, s);
        }
    }
}
