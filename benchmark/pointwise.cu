#include "bench.cuh"
#include "cuops/ops/pointwise.h"
#include "cuops/pointwise_ref.hpp"

namespace tf = cuops::tf;
namespace bench = cuops::bench;
using bench::Buffer;

static std::string shape(int rows, int cols) {
    return "rows=" + std::to_string(rows) + " cols=" + std::to_string(cols);
}

static void compare_rows(bench::Suite& b, int rows, int cols, bool edges = false) {
    constexpr float eps = 1e-5f;
    const auto n = std::size_t(rows) * cols;
    const auto label = shape(rows, cols);
    auto hx = bench::to_half(bench::random_floats(n, 101, 3));
    auto hy = bench::to_half(bench::random_floats(n, 102));
    if (edges) {
        std::fill_n(hx.begin(), cols, __float2half(0));
        std::fill_n(hy.begin(), cols, __float2half(0));
        std::fill_n(hx.begin() + cols, cols, __float2half(1.25f));
    }
    const auto hg = bench::to_half(bench::random_floats(cols, 103, 1.5f));
    const auto hb = bench::to_half(bench::random_floats(cols, 104, .5f));
    Buffer<half> x(n), y(n), gamma(cols), beta(cols), tmp(n), out(n);
    x.upload(hx, b.stream);
    y.upload(hy, b.stream);
    gamma.upload(hg, b.stream);
    beta.upload(hb, b.stream);
    const auto rx = bench::to_float(hx), ry = bench::to_float(hy);
    const auto rg = bench::to_float(hg), rb = bench::to_float(hb);
    std::vector<float> residual(n), expected(n);
    for (std::size_t i = 0; i < n; ++i) residual[i] = rx[i] + ry[i];
    // Match the residual stream stored for the next layer, including FP16 rounding.
    residual = bench::to_float(bench::to_half(residual));
    tf::ref::norm(residual.data(), rg.data(), nullptr, expected.data(), rows, cols, eps);

    auto separate = [&] {
        tf::add(x.data(), y.data(), tmp.data(), n, b.stream);
        tf::rms_norm(tmp.data(), gamma.data(), out.data(), rows, cols, eps, b.stream);
    };
    auto fused = [&] {
        tf::add_rms_norm(x.data(), y.data(), gamma.data(), tmp.data(), out.data(),
                         rows, cols, eps, b.stream);
    };
    auto verify = [&](const std::string& mode, const Buffer<half>& sum) {
        bench::check(mode + " residual", sum.download(b.stream), residual, 0, 0);
        bench::check(mode + " RMSNorm", out.download(b.stream), expected, 6e-4f, 1e-3f);
    };
    separate();
    verify("separate", tmp);
    // Prevent a missing output write from passing because the prior launch wrote it.
    tmp.upload(hy, b.stream);
    out.upload(hx, b.stream);
    fused();
    verify("fused", tmp);
    if (edges) {
        tf::add_rms_norm(x.data(), y.data(), gamma.data(), x.data(), out.data(),
                         rows, cols, eps, b.stream);
        verify("in-place", x);
        x.upload(hx, b.stream);
    }
    b.measure("add_rms_norm", "separate", label, separate);
    b.measure("add_rms_norm", "fused", label, fused);

    auto layer = [&] {
        tf::layer_norm(x.data(), gamma.data(), beta.data(), out.data(), rows, cols, eps, b.stream);
    };
    tf::ref::norm(rx.data(), rg.data(), rb.data(), expected.data(), rows, cols, eps);
    layer();
    bench::check("LayerNorm", out.download(b.stream), expected, 6e-4f, 1e-3f);
    b.measure("layer_norm", "fp16", label, layer);

    auto silu_mul = [&] {
        tf::silu(x.data(), tmp.data(), n, b.stream);
        tf::multiply(tmp.data(), y.data(), out.data(), n, b.stream);
    };
    auto swiglu = [&] { tf::swiglu(x.data(), y.data(), out.data(), n, b.stream); };
    tf::ref::swiglu(rx.data(), ry.data(), expected.data(), n);
    silu_mul();
    // The split path rounds the SiLU intermediate to half before multiplying.
    bench::check("SiLU then multiply", out.download(b.stream), expected, 3e-5f, 1.5e-3f);
    out.upload(hx, b.stream);
    swiglu();
    bench::check("SwiGLU", out.download(b.stream), expected, 3e-5f, 8e-4f);
    b.measure("swiglu", "separate", label, silu_mul);
    b.measure("swiglu", "fused", label, swiglu);
}

static void embedding(bench::Suite& b, int rows, int cols, int vocab, bool edges = false) {
    const auto ht = bench::to_half(bench::random_floats(std::size_t(vocab) * cols, 105));
    std::vector<int> ids(rows);
    for (int r = 0; r < rows; ++r) ids[r] = (r * 43) % vocab;
    if (edges) {
        ids[1] = -1;
        ids[2] = vocab;
        ids[3] = ids[4] = vocab - 1;
    }
    std::vector<float> expected(std::size_t(rows) * cols);
    tf::ref::embedding(ids.data(), bench::to_float(ht).data(), expected.data(), rows, cols, vocab);
    Buffer<half> table(ht.size()), out(expected.size());
    Buffer<int> index(rows);
    index.upload(ids, b.stream);
    table.upload(ht, b.stream);
    auto launch = [&] {
        tf::embedding(index.data(), table.data(), out.data(), rows, cols, vocab, b.stream);
    };
    launch();
    bench::check("embedding", out.download(b.stream), expected, 0, 0);
    b.measure("embedding", "gather", shape(rows, cols) + " vocab=" + std::to_string(vocab), launch);
}

static void greedy(bench::Suite& b, int rows, int vocab, bool edges = false) {
    auto logits = bench::to_half(bench::random_floats(std::size_t(rows) * vocab, 106));
    if (edges) {
        // Equal maxima within one lane, across warps and across CTA iterations.
        std::fill_n(logits.begin(), vocab, __float2half(-3));
        logits[vocab + 9] = logits[vocab + 256] = __float2half(4);
        logits[2 * vocab + 5] = logits[2 * vocab + 261] = __float2half(4);
        logits[3 * vocab + 31] = logits[3 * vocab + 127] = __float2half(4);
        logits[4 * vocab + vocab - 1] = __float2half(4);
    }
    const auto host = bench::to_float(logits);
    std::vector<int> expected(rows);
    for (int r = 0; r < rows; ++r) {
        const auto first = host.begin() + std::size_t(r) * vocab;
        expected[r] = int(std::max_element(first, first + vocab) - first);
    }
    Buffer<half> data(logits.size());
    Buffer<int> ids(rows);
    data.upload(logits, b.stream);
    auto launch = [&] { tf::greedy(data.data(), ids.data(), rows, vocab, b.stream); };
    launch();
    bench::check("greedy", ids.download(b.stream), expected, 0, 0);
    b.measure("greedy", "top1", "rows=" + std::to_string(rows) + " vocab=" +
              std::to_string(vocab), launch);
}

int main(int argc, char** argv) {
    return bench::run(argc, argv, [](bench::Suite& b) {
        compare_rows(b, 3, 1, true);
        compare_rows(b, 7, 513, true);
        embedding(b, 8, 37, 19, true);
        greedy(b, 1, 1);
        greedy(b, 7, 529, true);
        if (!b.quick) {
            compare_rows(b, 1, 4096);
            compare_rows(b, 256, 4096);
            compare_rows(b, 128, 11008);
            embedding(b, 256, 1024, 4096);
            greedy(b, 8, 128256);
        }
    });
}
