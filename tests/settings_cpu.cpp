#include "cuops/settings.hpp"

#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace {
constexpr auto path = "test-settings.yaml";

cuops::RuntimeSettings load(const char* text) {
    std::ofstream out(path);
    out << text;
    out.close();
    if (!out) throw std::runtime_error("cannot write test configuration");
    return cuops::load_settings(path);
}

void reject(const char* text) {
    try {
        load(text);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(std::string("accepted invalid settings: ") + text);
}
}  // namespace

int main() try {
    const auto defaults = cuops::load_settings();
    const auto custom = load(
        "conv1d: {length: 513, threads: 128}\n"
        "quick_benchmark: {samples: 3}\n"
        "quick: {linear: [[2, 35, 42]]}\n"
        "extra: {decoder: {tokens: 2}}\n"
        "study_groups: [8, 16]\n");
    if (custom.conv1d.length != 513 || custom.conv1d.threads != 128 ||
        custom.conv1d.repeats != defaults.conv1d.repeats || custom.quick_benchmark.samples != 3 ||
        custom.benchmark.samples != defaults.benchmark.samples || custom.quick.linear.size() != 1 ||
        custom.quick.linear[0][1] != 35 || custom.extra.tokens != 2 ||
        custom.extra.decoder.heads != defaults.extra.decoder.heads || custom.study_groups.size() != 2)
        throw std::runtime_error("incorrect settings overlay");

    reject("benchmark: {repeats: 0}");
    reject("benchmark: {samples: 1, samples: 2}");
    reject("benchmark: {sampls: 2}");
    reject("relu: {threads: 1025}");
    reject("quick: {quant: [[1, 2, 3]]}");
    reject("quick: {attention: [[1, 2, 2, 3, 2, 64, 1, 0]]}");
    reject("quick: {greedy: [[3, 64, 1]]}");
    reject("quick: {decoder: {tokens: 1}}");
    reject("study_groups: [32, -1]");
    std::remove(path);
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
