#include "bench.cuh"
#include "attention_gemm.cuh"
#include "cuops/ops/attention.h"
#include "cuops/attention_ref.hpp"

namespace tf = cuops::tf;
namespace bench = cuops::bench;
using bench::Buffer;

static void check_softmax(bench::Suite& b) {
    constexpr float masked = -std::numeric_limits<float>::infinity();
    for (int cols : {1, 67, 511, 512, 513, 1031, 2048, 4096}) {
        const int rows = cols == 2048 ? 32 : cols == 4096 ? 128 : 7;
        auto logits = bench::random_floats(rows*cols, 1, 100);
        std::fill_n(logits.begin(), cols, masked);
        std::fill_n(logits.begin()+cols, cols-1, masked); // Entirely masked prefix.
        logits[2*cols] = 1024.f;
        logits[3*cols-1] = 1025.f;
        std::fill_n(logits.begin()+3*cols, cols, -10000.f);
        if (cols > 1024) std::fill_n(logits.begin()+4*cols+512, 512, masked);
        auto expected = logits;
        tf::ref::softmax(expected.data(), rows, cols);
        Buffer<float> input(logits.size()), out(logits.size());
        input.upload(logits, b.stream);
        const std::string shape = "rows=" + std::to_string(rows) + " cols=" + std::to_string(cols);
        auto warp = [&] { tf::softmax_out(input.data(), out.data(), rows, cols, b.stream); };
        auto block = [&] { tf::block_online_softmax(input.data(), out.data(), rows, cols, b.stream); };
        for (bool tiled : {false, true}) {
            CUDA_CHECK(cudaMemsetAsync(out.data(), 0xff, out.size()*sizeof(float), b.stream));
            if (tiled) block(); else warp();
            const std::string label = tiled ? "block_online" : "warp";
            bench::check(label + " " + shape, out.download(b.stream), expected, 2e-6f, 2e-6f);
        }
        out.upload(logits, b.stream);
        tf::block_online_softmax(out.data(), out.data(), rows, cols, b.stream);
        bench::check("block in-place " + shape, out.download(b.stream), expected, 2e-6f, 2e-6f);
        if (cols >= 2048) {
            b.measure("softmax", "warp", shape, warp);
            b.measure("softmax", "block_online", shape, block);
        }
    }
}

// Different heads peak at opposite ends of the cache. Two nearly equal
// maxima straddle split boundaries and exp(score) would overflow FP32.
static void check_split_merge(bench::Suite& b) {
    constexpr int heads = 4, dim = 128, len = 257;
    std::vector<float> q(heads*dim), k(len*dim), v(len*dim);
    for (int h = 0; h < heads; ++h) q[h*dim] = (h-1)*16.f;
    for (int j = 0; j < len; ++j) {
        k[j*dim] = j == 0 ? -100.f : j == 64 ? 99.5f : j == len-1 ? 100.f : 0.f;
        std::fill_n(v.begin()+j*dim, dim, j < 128 ? -1.f : 1.f);
    }
    std::vector<float> expected(q.size());
    tf::ref::attention(q.data(), k.data(), v.data(), expected.data(), 1, 1, len, heads, 1, dim, true);
    Buffer<half> dq(q.size()), dk(k.size()), dv(v.size()), out(q.size());
    dq.upload(bench::to_half(q), b.stream);
    dk.upload(bench::to_half(k), b.stream);
    dv.upload(bench::to_half(v), b.stream);
    Buffer<float> tmp(tf::flash_decode_workspace_floats(1, heads, dim, 32));
    auto launch = [&](int splits, std::size_t n) {
        tf::flash_decode(dq.data(), dk.data(), dv.data(), out.data(), 1, len, heads, 1, dim,
                         {tmp.data(), n, splits}, b.stream);
    };
    for (int splits : {1, 2, 3, 7, 32}) {
        CUDA_CHECK(cudaMemsetAsync(out.data(), 0xff, out.size()*sizeof(half), b.stream));
        launch(splits, tf::flash_decode_workspace_floats(1, heads, dim, splits));
        bench::check("flash extreme splits=" + std::to_string(splits), out.download(b.stream),
                     expected, 6e-4f, 1e-3f);
    }
    try {
        launch(32, tmp.size()-1);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("flash_decode accepted undersized scratch");
}

static void compare_rope_kv(bench::Suite& b, int batch, int seq, int h, int kv,
                            int dim, int capacity, int offset, bool check_in_place = false) {
    const auto host_q = bench::to_half(bench::random_floats(batch * seq * h * dim, 2));
    const auto host_k = bench::to_half(bench::random_floats(batch * seq * kv * dim, 3));
    const auto host_v = bench::to_half(bench::random_floats(host_k.size(), 4));
    Buffer<half> q(host_q.size()), k(host_k.size()), v(host_v.size());
    Buffer<half> oq(host_q.size()), ok(host_k.size());
    q.upload(host_q, b.stream);
    k.upload(host_k, b.stream);
    v.upload(host_v, b.stream);
    auto rq = bench::to_float(host_q), rk = bench::to_float(host_k);
    tf::ref::rope(rq.data(), rk.data(), batch, seq, h, kv, dim, offset, 10000);
    const std::vector<float> sentinel(std::size_t(batch) * capacity * kv * dim, 9);
    auto cache_k = sentinel, cache_v = sentinel;
    Buffer<half> ck(cache_k.size()), cv(cache_v.size());
    tf::ref::append_kv(rk.data(), bench::to_float(host_v).data(),
                       cache_k.data(), cache_v.data(), batch, seq, capacity, kv, dim, offset);

    // Both variants read immutable inputs. No reset or copy in the timed path.
    auto separate = [&] {
        tf::rope_out(q.data(), k.data(), oq.data(), ok.data(), batch, seq, h, kv, dim,
                     offset, 10000, b.stream);
        tf::append_kv(ok.data(), v.data(), ck.data(), cv.data(), batch, seq, capacity,
                      kv, dim, offset, b.stream);
    };
    auto fused = [&] {
        tf::rope_append_kv(q.data(), k.data(), v.data(), oq.data(), ck.data(), cv.data(),
                           batch, seq, capacity, h, kv, dim, offset, 10000, b.stream);
    };
    auto verify = [&](const std::string& label, auto launch) {
        ck.upload(bench::to_half(sentinel), b.stream);
        cv.upload(bench::to_half(sentinel), b.stream);
        oq.upload(host_q, b.stream);
        launch();
        bench::check(label + " Q", oq.download(b.stream), rq, 1e-3f, 2e-4f);
        bench::check(label + " cache K", ck.download(b.stream), cache_k, 1e-3f, 2e-4f);
        bench::check(label + " cache V", cv.download(b.stream), cache_v, 0, 0);
    };
    verify("RoPE+KV separate", separate);
    verify("RoPE+KV fused", fused);
    if (check_in_place) {
        verify("RoPE+KV in-place Q", [&] {
            tf::rope_append_kv(oq.data(), k.data(), v.data(), oq.data(), ck.data(), cv.data(),
                               batch, seq, capacity, h, kv, dim, offset, 10000, b.stream);
        });
        oq.upload(host_q, b.stream);
        ok.upload(host_k, b.stream);
        tf::rope(oq.data(), ok.data(), batch, seq, h, kv, dim, offset, 10000, b.stream);
        bench::check("in-place Q", oq.download(b.stream), rq, 6e-4f, 2e-4f);
        bench::check("in-place K", ok.download(b.stream), rk, 6e-4f, 2e-4f);
    }
    const std::string shape = "B=" + std::to_string(batch) + " S=" + std::to_string(seq) +
        " H=" + std::to_string(h) + " KV=" + std::to_string(kv) + " D=" + std::to_string(dim) +
        " capacity=" + std::to_string(capacity) + " offset=" + std::to_string(offset);
    b.measure("rope_kv", "separate", shape, separate);
    b.measure("rope_kv", "fused", shape, fused);
}

static void compare(bench::Suite& b, int batch, int seq, int len, int h, int kv, int dim,
                    bool causal = true, int padding = 0) {
    const int capacity = len + padding;
    const auto rows = std::size_t(batch) * seq * h;
    const auto nq = rows * dim, nkv = std::size_t(batch) * capacity * kv * dim;
    const auto host_q = bench::to_half(bench::random_floats(nq, 11));
    const auto host_k = bench::to_half(bench::random_floats(nkv, 12));
    const auto host_v = bench::to_half(bench::random_floats(nkv, 13));
    std::vector<float> expected(nq);
    tf::ref::attention(bench::to_float(host_q).data(), bench::to_float(host_k).data(),
                       bench::to_float(host_v).data(), expected.data(),
                       batch, seq, len, h, kv, dim, causal, capacity);

    Buffer<half> q(nq), k(nkv), v(nkv), separate(nq), fused(nq), baseline(nq);
    Buffer<float> scores(rows * len);
    q.upload(host_q, b.stream);
    k.upload(host_k, b.stream);
    v.upload(host_v, b.stream);
    auto materialized = [&] {
        tf::attention_unfused(q.data(), k.data(), v.data(), separate.data(), scores.data(),
                              batch, seq, len, h, kv, dim, causal, b.stream, capacity);
    };
    auto online = [&] {
        tf::attention(q.data(), k.data(), v.data(), fused.data(), batch, seq, len, h, kv, dim,
                      causal, b.stream, capacity);
    };
    const int splits = seq == 1 ? tf::flash_decode_splits(batch, h, kv, len) : 1;
    Buffer<float> scratch(tf::flash_decode_workspace_floats(batch, h, dim, splits));
    auto flash = [&](int parts) {
        tf::flash_decode(q.data(), k.data(), v.data(), fused.data(), batch, len, h, kv, dim,
                         {scratch.data(), scratch.size(), parts}, b.stream, capacity);
    };
    const std::string shape = "B=" + std::to_string(batch) + " S=" + std::to_string(seq) +
        " L=" + std::to_string(len) + " H=" + std::to_string(h) + " KV=" + std::to_string(kv) +
        " D=" + std::to_string(dim) + " capacity=" + std::to_string(capacity) +
        " causal=" + std::to_string(causal);
    bench::GemmAttention gemm(b, q.data(), k.data(), v.data(), baseline.data(), scores.data(),
                              batch, seq, len, h, kv, dim, causal, capacity);
    using Backend = bench::GemmBackend;
    std::vector<std::pair<const char*, Backend>> variants = {
        {"baseline", Backend::Baseline}, {"thread_tile", Backend::ThreadTile},
        {"thread_tile_vectorized", Backend::ThreadTileVectorized}};
    if (seq % 64 == 0 && len % 64 == 0 && dim % 64 == 0) {
        variants.emplace_back("wmma64", Backend::Wmma);
        variants.emplace_back("mma64", Backend::Mma);
        variants.emplace_back("mma32", Backend::Mma32);
    } else if (seq == 1 && h / kv == 4 && dim == 128 && len >= 1024 && len % 128 == 0) {
        variants.emplace_back("block_reduce", Backend::BlockReduce);
        variants.emplace_back("split_k8", Backend::SplitK8);
    }
    variants.emplace_back("custom_gemm", Backend::Custom);
    variants.emplace_back("cublas", Backend::Cublas);
    const bool fuse = len == 128 || len == 256 || len == 2048 || len == 4096;
    {
        cuops::NvtxRange verify(("verify/attention/" + shape).c_str());
        materialized();
        online();
        bench::check("materialized " + shape, separate.download(b.stream), expected, 6e-4f, 1e-3f);
        bench::check("online " + shape, fused.download(b.stream), expected, 6e-4f, 1e-3f);
        if (seq == 1) {
            for (int parts : {1, splits}) {
                CUDA_CHECK(cudaMemsetAsync(fused.data(), 0xff, nq*sizeof(half), b.stream));
                if (scratch.size())
                    CUDA_CHECK(cudaMemsetAsync(scratch.data(), 0xff, scratch.size()*sizeof(float), b.stream));
                flash(parts);
                bench::check("gqa_flash splits=" + std::to_string(parts) + " " + shape,
                             fused.download(b.stream), expected, 6e-4f, 1e-3f);
                if (splits == 1) break;
            }
        }
        auto verify_gemm = [&](const std::string& name, auto launch) {
            // Poison reused storage so an incomplete GEMM cannot pass on stale results.
            CUDA_CHECK(cudaMemsetAsync(scores.data(), 0xff, scores.size() * sizeof(float), b.stream));
            CUDA_CHECK(cudaMemsetAsync(baseline.data(), 0xff, nq * sizeof(half), b.stream));
            launch();
            bench::check(name + " " + shape, baseline.download(b.stream), expected, 6e-4f, 1e-3f);
        };
        if (fuse) {
            verify_gemm("custom_fused", [&] { gemm.run(Backend::Custom, true); });
            verify_gemm("cublas_fused", [&] { gemm.run(Backend::Cublas, true); });
        }
        for (auto option : variants)
            verify_gemm(option.first, [&] { gemm.run(option.second); });
    }
    b.measure("attention", "materialized", shape, materialized);
    b.measure("attention", "online", shape, online);
    if (seq == 1) {
        if (splits > 1)
            b.measure("attention", "gqa_single", shape, [&] { flash(1); });
        b.measure("attention", "gqa_flash", shape, [&] { flash(splits); });
    }
    if (fuse) {
        b.measure("attention", "custom_fused", shape, [&] { gemm.run(Backend::Custom, true); });
        b.measure("attention", "cublas_fused", shape, [&] { gemm.run(Backend::Cublas, true); });
    }
    for (auto option : variants)
        b.measure("attention", option.first, shape, [&] { gemm.run(option.second); });
    // All PV microbenchmarks consume the same immutable cuBLAS-derived probabilities.
    for (auto option : variants) {
        b.measure("attention_qk", option.first, shape, [&] { gemm.run_qk(option.second); });
        b.measure("attention_pv", option.first, shape, [&] { gemm.run_pv(option.second); });
    }
}

int main(int argc, char** argv) {
    return bench::run(argc, argv, [](bench::Suite& b, const cuops::Cases& inputs) {
        if (&inputs == &b.config.quick) {
            check_softmax(b);
            check_split_merge(b);
        }
        for (auto [batch, seq, h, kv, dim, cap, offset, inplace] : inputs.rope)
            compare_rope_kv(b, batch, seq, h, kv, dim, cap, offset, inplace);
        for (auto [batch, seq, len, h, kv, dim, causal, pad] : inputs.attention)
            compare(b, batch, seq, len, h, kv, dim, causal, pad);
    });
}
