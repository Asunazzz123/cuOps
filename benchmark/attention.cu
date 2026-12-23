#include "bench.cuh"
#include "cuops/ops/attention.h"
#include "cuops/attention_ref.hpp"

namespace tf = cuops::tf;
namespace bench = cuops::bench;
using bench::Buffer;

static void check_softmax(bench::Suite& b) {
    auto logits = bench::random_floats(7 * 67, 1, 100);
    std::fill_n(logits.begin(), 67, -std::numeric_limits<float>::infinity());
    logits[69] = 1024;
    logits[70] = 1025;
    Buffer<float> scores(logits.size());
    scores.upload(logits, b.stream);
    tf::softmax(scores.data(), 7, 67, b.stream);
    tf::ref::softmax(logits.data(), 7, 67);
    bench::check("masked softmax", scores.download(b.stream), logits, 2e-6f, 2e-6f);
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

    Buffer<half> q(nq), k(nkv), v(nkv), separate(nq), fused(nq);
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
    const std::string shape = "B=" + std::to_string(batch) + " S=" + std::to_string(seq) +
        " L=" + std::to_string(len) + " H=" + std::to_string(h) + " KV=" + std::to_string(kv) +
        " D=" + std::to_string(dim) + " capacity=" + std::to_string(capacity) +
        " causal=" + std::to_string(causal);
    materialized();
    online();
    bench::check("materialized " + shape, separate.download(b.stream), expected, 6e-4f, 1e-3f);
    bench::check("online " + shape, fused.download(b.stream), expected, 6e-4f, 1e-3f);
    b.measure("attention", "materialized", shape, materialized);
    b.measure("attention", "online", shape, online);
}

int main(int argc, char** argv) {
    return bench::run(argc, argv, [](bench::Suite& b) {
        check_softmax(b);
        compare_rope_kv(b, 2, 5, 6, 2, 66, 11, 3, true);
        compare(b, 1, 7, 7, 3, 3, 13, false);  // bidirectional MHA, tail warp
        compare(b, 2, 5, 7, 6, 2, 48, true, 3);  // chunked GQA, padded cache
        compare(b, 2, 1, 131, 4, 1, 65, true, 7);  // MQA decode, split KV
        compare(b, 1, 3, 3, 2, 1, 256);
        if (!b.quick) {
            compare_rope_kv(b, 1, 256, 32, 8, 128, 256, 0);
            compare_rope_kv(b, 2, 1, 32, 8, 128, 2048, 2047);
            compare(b, 1, 128, 128, 16, 4, 64);
            compare(b, 1, 256, 256, 8, 2, 128);
            compare(b, 1, 1, 2048, 32, 8, 128);
            compare(b, 8, 1, 4096, 16, 4, 128);
        }
    });
}
