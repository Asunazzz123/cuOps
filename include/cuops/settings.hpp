#pragma once

#include "cuops/model.hpp"
#include <array>
#include <string>
#include <vector>

namespace cuops {

struct ExampleSettings {
    int length, repeats, threads;
};

struct Timing {
    int warmup, repeats, samples;
};

struct Cases {
    std::vector<std::array<int, 3>> linear, mma, fp4, rows, greedy;
    std::vector<std::array<int, 4>> quant, embedding;
    std::vector<std::array<int, 8>> attention, rope;
    tf::Config decoder;
    int tokens;
};

struct RuntimeSettings {
    ExampleSettings conv1d, relu;
    Timing benchmark, quick_benchmark;
    int decoder_group;
    std::vector<int> study_groups;
    Cases quick, extra;
};

// Load and validate once on the host, before allocating GPU resources.
RuntimeSettings load_settings(const std::string& overrides = {});
ExampleSettings example_settings(const std::string& op, int argc, char** argv);

}  // namespace cuops
