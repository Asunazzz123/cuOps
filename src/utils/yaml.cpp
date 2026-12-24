#include "yaml.h"
#include "cuops/settings.hpp"
#include "cuops/fp4_layout.hpp"

#include <set>
#include <stdexcept>

namespace cuops {

Settings::Settings(const std::string& path) : values_(YAML::LoadFile(path)) {
    if (!values_.IsMap()) {
        throw std::runtime_error("expected a YAML mapping in " + path);
    }
}

int Settings::get_int(const std::string& key) const {
    const YAML::Node value = values_[key];
    if (!value.IsDefined()) {
        throw std::runtime_error("missing setting: " + key);
    }
    try {
        return value.as<int>();
    } catch (const YAML::BadConversion&) {
        throw std::runtime_error("expected an integer for " + key);
    }
}

namespace {

void require(bool ok, const std::string& message) {
    if (!ok) throw std::invalid_argument(message);
}

// A partial override replaces whole sequences and individual scalar fields.
void merge(YAML::Node base, const YAML::Node& patch, const std::string& prefix = {}) {
    require(patch.IsMap(), "expected mapping at " + prefix);
    std::set<std::string> seen;
    for (const auto& entry : patch) {
        const auto key = entry.first.as<std::string>();
        const auto name = prefix + key;
        require(seen.insert(key).second, "duplicate setting: " + name);
        require(base[key].IsDefined(), "unknown setting: " + name);
        if (base[key].IsMap()) merge(base[key], entry.second, name + ".");
        else base[key] = entry.second;
    }
}

int number(const YAML::Node& node, const char* key, int max = INT_MAX) {
    const int value = node[key].as<int>(0);
    require(value > 0 && value <= max, std::string(key) + " must be in [1," + std::to_string(max) + "]");
    return value;
}

Timing timing(const YAML::Node& n) {
    return {number(n, "warmup", 100000), number(n, "repeats", 100000), number(n, "samples", 100000)};
}

ExampleSettings example(const YAML::Node& n) {
    // Leave room for the last partial block and the convolution radius.
    return {number(n, "length", INT_MAX - 1024), number(n, "repeats", 100000), number(n, "threads", 1024)};
}

template<std::size_t N>
void shapes(const YAML::Node& n, const char* key, std::vector<std::array<int, N>>& out,
            std::size_t positive = N) {
    const auto list = n[key];
    require(list.IsSequence() && list.size(), std::string(key) + " needs at least one shape");
    for (const auto& row : list) {
        require(row.IsSequence() && row.size() == N, std::string(key) + " expects " + std::to_string(N) + " fields");
        std::array<int, N> values;
        for (std::size_t i = 0; i < N; ++i) {
            values[i] = row[i].as<int>(-1);
            require(values[i] >= (i < positive ? 1 : 0), std::string("invalid dimension in ") + key);
        }
        out.push_back(values);
    }
}

Cases cases(const YAML::Node& n) {
    Cases c;
    shapes(n, "linear", c.linear);
    shapes(n, "mma", c.mma);
    shapes(n, "fp4", c.fp4);
    shapes(n, "quant", c.quant);
    shapes(n, "rows", c.rows, 2);
    shapes(n, "embedding", c.embedding, 3);
    shapes(n, "greedy", c.greedy, 2);
    shapes(n, "attention", c.attention, 6);
    shapes(n, "rope", c.rope, 6);

    for (const auto& shape : c.mma)
        require(shape[2] <= 131071, "mma K too large for INT32 accumulation");
    for (const auto& shape : c.quant)
        require(std::min(shape[2], shape[3]) <= 131071, "quant group too large for INT32 accumulation");
    for (auto [m, cols, k] : c.fp4) tf::fp4::validate(m, cols, k);
    for (auto [rows, cols, edge] : c.rows)
        require(edge <= 1 && (!edge || rows >= 2), "rows edge checks need >=2 rows");
    for (auto [rows, cols, vocab, edge] : c.embedding)
        require(edge <= 1 && (!edge || rows >= 5), "embedding edge checks need >=5 rows");
    for (auto [rows, vocab, edge] : c.greedy)
        require(edge <= 1 && (!edge || (rows >= 5 && vocab >= 262)), "greedy edge checks need >=5 rows and vocab >=262");
    for (auto [b, seq, len, h, kv, dim, causal, pad] : c.attention)
        require(causal <= 1 && (!causal || seq <= len) && pad <= INT_MAX - len &&
                h % kv == 0 && dim <= 256 && b <= INT_MAX / seq / h / dim &&
                b <= INT_MAX / (len + pad) / kv / dim && h <= INT_MAX / len && b <= INT_MAX / h / 6,
                "invalid attention shape or cache window");
    for (auto [b, seq, h, kv, dim, cap, offset, inplace] : c.rope)
        require(inplace <= 1 && offset <= cap - seq && h % kv == 0 && dim <= 256 && dim % 2 == 0 &&
                b <= INT_MAX / seq / h / dim && b <= INT_MAX / cap / kv / dim,
                "invalid rope shape or cache window");

    const auto d = n["decoder"];
    c.decoder = {number(d, "batch"), number(d, "capacity"), number(d, "heads"),
                 number(d, "kv_heads"), number(d, "dim"), number(d, "ffn"),
                 number(d, "vocab"), number(d, "depth"), d["epsilon"].as<float>(), d["theta"].as<float>()};
    c.tokens = number(d, "tokens");
    require(c.tokens >= 2, "decoder needs at least two tokens for prefill and decode");
    c.decoder.validate(c.tokens);
    return c;
}

}  // namespace

RuntimeSettings load_settings(const std::string& overrides) {
    YAML::Node root = YAML::LoadFile(CUOPS_RUNTIME_CONFIG);
#ifdef CUOPS_DEVICE_CONFIG
    const auto device = YAML::LoadFile(CUOPS_DEVICE_CONFIG);
    for (std::string op : {"conv1d", "relu"}) {
        const auto threads = device[op + "_threads_per_block"];
        if (threads) root[op]["threads"] = threads;
    }
#endif
    if (!overrides.empty()) merge(root, YAML::LoadFile(overrides));
    RuntimeSettings settings{example(root["conv1d"]), example(root["relu"]),
        timing(root["benchmark"]), timing(root["quick_benchmark"]), number(root, "decoder_group"),
        root["study_groups"].as<std::vector<int>>(), cases(root["quick"]), cases(root["extra"])};
    require(!settings.study_groups.empty(), "study_groups must be nonempty");
    for (int group : settings.study_groups) require(group > 0, "study_groups must be positive");
    return settings;
}

ExampleSettings example_settings(const std::string& op, int argc, char** argv) {
    const bool legacy = argc == 2 && argv[1][0] != '-';
    if (argc != 1 && !legacy && !(argc == 3 && std::string(argv[1]) == "--config"))
        throw std::invalid_argument("usage: " + op + " [--config FILE | device.yaml]");
    const auto config = load_settings(argc == 3 ? argv[2] : "");
    auto result = op == "conv1d" ? config.conv1d : config.relu;
    if (legacy) {
        const auto device = YAML::LoadFile(argv[1]);
        const auto key = op + "_threads_per_block";
        if (device[key]) result.threads = number(device, key.c_str(), 1024);
        else require(device["cuda_architecture"].IsDefined(), "missing setting: " + key);
    }
    return result;
}

}  // namespace cuops
