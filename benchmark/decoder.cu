#include "bench.cuh"
#include "cuops/ops/decoder.h"
#include "cuops/ops/quant.h"
#include "../tests/model_fixture.hpp"

#include <optional>

namespace {
using namespace cuops;
using bench::Buffer;
using tf::Quant;
using tf::ref::Floats;

// Only the fixture owns memory. The decoder accepts views so callers can
// supply checkpoint buffers, use another allocator or mix formats per layer.
struct Storage {
    std::vector<Buffer<half>> fp;
    std::vector<Buffer<std::uint8_t>> bytes;
    std::vector<Buffer<float>> scales;
    tf::DeviceModel model;

    Storage(const tf::Config& c, const tf::ref::HostModel& host,
            std::optional<Quant> fmt, int group, cudaStream_t stream) {
        auto upload = [&](const Floats& v) {
            auto& b = fp.emplace_back(v.size());
            b.upload(bench::to_half(v), stream);
            return b.data();
        };
        auto projection = [&](const Floats& w, int k) -> tf::Projection {
            if (!fmt) return {upload(w)};
            const int n = int(w.size() / k);
            auto& code = bytes.emplace_back(tf::quant_bytes(*fmt, n, k));
            auto& scale = scales.emplace_back(tf::quant_scales(n, k, group));
            Buffer<half> dense(w.size());
            dense.upload(bench::to_half(w), stream);
            tf::quantize(dense.data(), code.data(), scale.data(), n, k, group, *fmt, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return {nullptr, code.data(), scale.data(), group, *fmt};
        };
        const int h = c.hidden();
        model.embedding = upload(host.embedding);
        model.final_norm = upload(host.final_norm);
        model.lm_head = projection(host.lm_head, h);
        for (const auto& l : host.layers) {
            model.layers.push_back({upload(l.attn_norm), upload(l.ffn_norm),
                projection(l.q, h), projection(l.k, h), projection(l.v, h), projection(l.o, h),
                projection(l.gate, h), projection(l.up, h), projection(l.down, c.ffn)});
        }
    }
};

struct Graph {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    template<class F>
    Graph(cudaStream_t s, F fn) {
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        try {
            fn();
        } catch (...) {
            // End even invalidated captures before buffers begin unwinding.
            cudaStreamEndCapture(s, &graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        CUDA_CHECK(cudaStreamEndCapture(s, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    }
    ~Graph() {
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    Graph(const Graph&) = delete;
};

void experiment(bench::Suite& b, const tf::Config& c, int total, const std::string& name,
                std::optional<Quant> fmt = std::nullopt) {
    const int group = b.config.decoder_group;
    auto w = fixture::weights(c);
    Storage gpu(c, w, fmt, group, b.stream);
    if (fmt) fixture::quantize_model(c, w, group, *fmt);
    std::vector<int> ids(c.batch * total);
    for (int i = 0; i < int(ids.size()); ++i) ids[i] = int((std::size_t(i) * 13 + 7) % c.vocab);
    const auto reference = tf::ref::decoder(c, w, ids, total);
    Buffer<half> cache(c.cache_size()), scratch(c.workspace_size(total));
    Buffer<float> scores(std::size_t(c.batch) * total * c.heads * total);

    auto run = [&](int offset, int seq, bool split) {
        const int rows = c.batch * seq;
        const std::string shape = "B=" + std::to_string(c.batch) + " S=" + std::to_string(seq) +
            " prefix=" + std::to_string(offset) + " H=" + std::to_string(c.heads) +
            " KV=" + std::to_string(c.kv_heads) + " D=" + std::to_string(c.dim) +
            " F=" + std::to_string(c.ffn) + " V=" + std::to_string(c.vocab) +
            " layers=" + std::to_string(c.depth);
        const std::string op = "decoder_" + name;
        Buffer<int> input(rows);
        input.upload(fixture::chunk(ids, c.batch, 1, offset, seq), b.stream);
        const auto expected = fixture::chunk(reference, c.batch, c.vocab, offset, seq);
        Buffer<half> output(expected.size());
        auto execute = [&](tf::FlashDecodeWorkspace flash) {
            tf::decoder(c, gpu.model, b.handle, input.data(), seq, offset, cache.data(),
                        scratch.data(), output.data(), b.stream, split ? scores.data() : nullptr, flash);
        };
        auto forward = [&] { execute({}); };
        auto verify = [&](const std::string& label, auto fn) {
            // A graph replay must construct its own intermediates. Preserve
            // just the earlier KV history, never the result of eager warmup.
            CUDA_CHECK(cudaMemsetAsync(scratch.data(), 0xff, sizeof(half)*scratch.size(), b.stream));
            CUDA_CHECK(cudaMemset2DAsync(cache.data() + std::size_t(offset)*c.kv(),
                sizeof(half)*c.capacity*c.kv(), 0xff, sizeof(half)*seq*c.kv(),
                std::size_t(2)*c.depth*c.batch, b.stream));
            if (split)
                CUDA_CHECK(cudaMemsetAsync(scores.data(), 0xff, sizeof(float)*scores.size(), b.stream));
            CUDA_CHECK(cudaMemsetAsync(output.data(), 0xff, sizeof(half)*output.size(), b.stream));
            fn();
            // FP16 intermediate rounding accumulates over both residual blocks.
            bench::check(op + "/" + label + " " + shape, output.download(b.stream), expected, .008f, .006f);
            b.measure(op, label, shape, fn);
        };
        verify(split ? "separate" : "fused", forward);
        if (!split) {
            // Capture after cuBLAS initialization. Fixed pointers and prefix:
            // every replay overwrites the same cache slice, never advances it.
            Graph graph(b.stream, forward);
            verify("fused_graph", [&] { CUDA_CHECK(cudaGraphLaunch(graph.exec, b.stream)); });
            if (seq == 1) {
                const int parts = tf::flash_decode_splits(c.batch, c.heads, c.kv_heads, offset+1);
                Buffer<float> tmp(tf::flash_decode_workspace_floats(c.batch, c.heads, c.dim, parts));
                auto decode = [&] { execute({tmp.data(), tmp.size(), parts}); };
                verify("gqa_flash", decode);
                Graph flash_graph(b.stream, decode);
                verify("gqa_flash_graph", [&] { CUDA_CHECK(cudaGraphLaunch(flash_graph.exec, b.stream)); });
            }
        }
    };
    for (bool split : {true, false}) {
        CUDA_CHECK(cudaMemsetAsync(cache.data(), 0xff, sizeof(half)*cache.size(), b.stream));
        run(0, total - 1, split);
        run(total - 1, 1, split);
    }
}

}  // namespace

int main(int argc, char** argv) {
    return cuops::bench::run(argc, argv, [](cuops::bench::Suite& b, const cuops::Cases& inputs) {
        const auto& c = inputs.decoder;
        const int tokens = inputs.tokens;
        experiment(b, c, tokens, "fp16");
        experiment(b, c, tokens, "w8a16", Quant::Int8);
        experiment(b, c, tokens, "w4a16", Quant::Int4);
        experiment(b, c, tokens, "e4m3_a16", Quant::FP8);
        experiment(b, c, tokens, "e2m1_a16", Quant::FP4);
    });
}
