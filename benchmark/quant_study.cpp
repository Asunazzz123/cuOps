#include "../tests/model_fixture.hpp"
#include "cuops/settings.hpp"
#include <cstdio>
#include <utility>

// CPU-only accuracy study: same dyadic weights and tokens as the decoder
// experiment, FP32 intermediate tensors, no timing or GPU simulation.
int main(int argc, char** argv) try {
    using namespace cuops::tf;
    if (argc != 1 && !(argc == 3 && std::string(argv[1]) == "--config"))
        throw std::invalid_argument("usage: study_quant [--config FILE]");
    const auto settings = cuops::load_settings(argc == 3 ? argv[2] : "");
    const auto& c = settings.extra.decoder;
    const int h = c.hidden(), s = settings.extra.tokens, rows = c.batch * s;
    std::vector<int> ids(rows);
    for (int i = 0; i < rows; ++i) ids[i] = int((std::size_t(i) * 13 + 7) % c.vocab);
    const auto original = fixture::weights(c);
    const auto reference = ref::decoder(c, original, ids, s);
    std::puts("format,group,payload_bytes,scale_bytes,fp16_weight_ratio,logits_relative_l2,top1_changes,tokens");
    for (const auto& format : {std::pair{Quant::Int8,"INT8"}, {Quant::Int4,"INT4"},
                            {Quant::FP8,"E4M3"}, {Quant::FP4,"E2M1"}}) {
        const auto fmt = format.first;
        for (int group : settings.study_groups) {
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
            for (int t = 0; t < rows; ++t) {
                auto top = [&](const auto& values) {
                    auto begin = values.begin() + std::size_t(t) * c.vocab;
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
                for (int rows : {h, h, c.kv(), c.kv(), c.ffn, c.ffn}) count(rows, h);
                count(h, c.ffn);
            }
            count(c.vocab, h);
            std::printf("%s,%d,%zu,%zu,%.6f,%.8f,%d,%d\n", format.second, group, payload, scales,
                        double(baseline) / (payload + scales), std::sqrt(diff / energy), changed, rows);
        }
    }
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
