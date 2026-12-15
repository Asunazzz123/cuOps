#include "bench.cuh"
#include "cuops/linear_ref.hpp"
#include "cuops/quant_ref.hpp"
#include "cuops/ops/linear.h"
#include "cuops/ops/quant.h"

namespace {

namespace tf = cuops::tf;
namespace bench = cuops::bench;
using tf::Quant;

struct Quantized {
    std::vector<std::uint8_t> payload;
    std::vector<float> scales;
    bench::Buffer<std::uint8_t> dp;
    bench::Buffer<float> ds;

    Quantized(Quant fmt, int rows, int k, int group)
        : payload(tf::quant_bytes(fmt, rows, k)), scales(tf::quant_scales(rows, k, group)),
          dp(payload.size()), ds(scales.size()) {}

    void validate(const std::string& label, const std::vector<float>& input,
                  int rows, int k, int group, Quant fmt, cudaStream_t stream) {
        tf::ref::quantize(input.data(), payload.data(), scales.data(), rows, k, group, fmt);
        bench::check(label + "/codes", dp.download(stream), payload, 0, 0);
        bench::check(label + "/scales", ds.download(stream), scales, 0, 0);
    }
};

// Quantization error is a separate statistic from the correctness gate.
void report_error(const std::string& label, const std::vector<half>& y,
                  const std::vector<float>& dense) {
    double diff2 = 0, norm2 = 0;
    for (std::size_t i = 0; i < y.size(); ++i) {
        const double d = __half2float(y[i]) - dense[i];
        diff2 += d * d;
        norm2 += double(dense[i]) * dense[i];
    }
    std::fprintf(stderr, "%s relative_L2_vs_dense=%.6g\n", label.c_str(),
                 std::sqrt(diff2 / std::max(norm2, 1.e-30)));
}

void run_shape(bench::Suite& b, int m, int n, int k, int group) {
    const std::string shape = "M=" + std::to_string(m) + " N=" + std::to_string(n) +
                              " K=" + std::to_string(k) + " G=" + std::to_string(group);
    const auto x = bench::to_half(bench::random_floats(std::size_t(m) * k, 83));
    auto w = bench::to_half(bench::random_floats(std::size_t(n) * k, 91, 1.f / std::sqrt(float(k))));
    std::fill_n(w.begin(), std::min(group, k), __float2half(0.f));  // zero-scale guard
    const auto xf = bench::to_float(x), wf = bench::to_float(w);
    std::vector<float> dense(std::size_t(m) * n), expected(dense.size());
    tf::ref::linear(xf.data(), wf.data(), dense.data(), m, n, k);
    const auto s = b.stream;
    bench::Buffer<half> dx(x.size()), dw(w.size()), restored(w.size()), dy(dense.size());
    dx.upload(x, s);
    dw.upload(w, s);

    auto test = [&](const std::string& name, const std::vector<float>& ref, auto fn) {
        CUDA_CHECK(cudaMemsetAsync(dy.data(), 0xff, dy.size() * sizeof(half), s));
        fn();
        const auto y = dy.download(s);
        bench::check(name + " " + shape, y, ref, 5.e-4f, 1.e-3f);
        report_error(name + " " + shape, y, dense);
        b.measure("quant_linear", name, shape, fn);
    };
    test("dense_fp16", dense, [&] {
        tf::linear(b.handle, dx.data(), dw.data(), dy.data(), m, n, k, s);
    });

    auto run_format = [&](Quant fmt, const std::string& name) {
        Quantized weight(fmt, n, k, group);
        auto pack = [&] {
            tf::quantize(dw.data(), weight.dp.data(), weight.ds.data(), n, k, group, fmt, s);
        };
        pack();
        weight.validate(name, wf, n, k, group, fmt, s);
        std::fprintf(stderr, "%s %s weight_bytes=%zu scale_bytes=%zu\n", name.c_str(),
                     shape.c_str(), weight.payload.size(), weight.scales.size() * sizeof(float));
        b.measure("quantize_weight", name, shape, pack);

        // Both paths consume the same prepacked weights. For the split path,
        // include materialization on every iteration, not the offline pack.
        std::vector<float> decoded(w.size());
        tf::ref::dequantize(weight.payload.data(), weight.scales.data(), decoded.data(),
                            n, k, group, fmt);
        const auto rounded = bench::to_half(decoded);
        auto unpack = [&] {
            tf::dequantize(weight.dp.data(), weight.ds.data(), restored.data(), n, k, group, fmt, s);
        };
        CUDA_CHECK(cudaMemsetAsync(restored.data(), 0xff, restored.size() * sizeof(half), s));
        unpack();
        bench::check(name + "/dequant", restored.download(s), rounded, 0, 0);
        decoded = bench::to_float(rounded);
        tf::ref::linear(xf.data(), decoded.data(), expected.data(), m, n, k);
        test(name + "_dequant_cublas", expected, [&] {
            unpack();
            tf::linear(b.handle, dx.data(), restored.data(), dy.data(), m, n, k, s);
        });
        test(name + "_fused", expected, [&] {
            tf::quant_linear(dx.data(), weight.dp.data(), weight.ds.data(), dy.data(),
                             m, n, k, group, fmt, s);
        });

        if (fmt != Quant::Int8) return;
        Quantized act(fmt, m, k, group);
        auto quantize_x = [&] {
            tf::quantize(dx.data(), act.dp.data(), act.ds.data(), m, k, group, fmt, s);
        };
        quantize_x();
        act.validate("w8a8/x", xf, m, k, group, fmt, s);
        tf::ref::w8a8_linear(act.payload.data(), act.scales.data(), weight.payload.data(),
                             weight.scales.data(), expected.data(), m, n, k, group);
        auto dp4a = [&] {
            tf::w8a8_linear(act.dp.data(), act.ds.data(), weight.dp.data(), weight.ds.data(),
                            dy.data(), m, n, k, group, s);
        };
        test("w8a8_dp4a", expected, dp4a);
        test("w8a8_quantize_x_dp4a", expected, [&] { quantize_x(); dp4a(); });
    };
    run_format(Quant::Int8, "w8a16");
    run_format(Quant::Int4, "w4a16");
    run_format(Quant::FP8, "e4m3_a16");
    run_format(Quant::FP4, "e2m1_a16");
}

}  // namespace

int main(int argc, char** argv) {
    return cuops::bench::run(argc, argv, [](cuops::bench::Suite& b) {
        run_shape(b, 1, 17, 37, 5);      // odd row/group, partial bytes
        run_shape(b, 5, 35, 267, 129);   // second DP4A iteration, tail group
        if (!b.quick) {
            run_shape(b, 1, 1024, 1024, 32);
            run_shape(b, 1, 1024, 1024, 128);
            run_shape(b, 64, 1024, 1024, 128);
        }
    });
}
