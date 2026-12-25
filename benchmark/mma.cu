#include "bench.cuh"
#include "cuops/linear_ref.hpp"
#include "cuops/mma_layout.hpp"
#include "cuops/quant_ref.hpp"
#include "cuops/ops/linear.h"
#include "cuops/ops/mma.h"
#include "cuops/ops/quant.h"

namespace {

namespace bench = cuops::bench;
namespace tf = cuops::tf;
using tf::Quant;

// All variants consume the same prequantized operands, one scale per row.
// Keep calibration outside timing. Decode the packed bytes on CPU using
// scalar format arithmetic independent of CUDA's conversions and MMA.
struct Operand {
    int rows, k;
    Quant fmt;
    bench::Buffer<std::uint8_t> packed;
    bench::Buffer<float> scales;
    bench::Buffer<half> dense;

    Operand(int rows, int k, Quant fmt, unsigned seed, float amplitude, cudaStream_t stream)
        : rows(rows), k(k), fmt(fmt), packed(std::size_t(rows) * k), scales(rows),
          dense(packed.size()) {
        dense.upload(bench::to_half(bench::random_floats(packed.size(), seed, amplitude)), stream);
        tf::quantize(dense.data(), packed.data(), scales.data(), rows, k, k, fmt, stream);
    }

    std::vector<float> decode_cpu(cudaStream_t stream) const {
        auto data = packed.download(stream);
        auto scale = scales.download(stream);
        std::vector<float> values(packed.size());
        tf::ref::dequantize(data.data(), scale.data(), values.data(), rows, k, k, fmt);
        return values;
    }

    void unpack(cudaStream_t stream) {
        tf::dequantize(packed.data(), scales.data(), dense.data(), rows, k, k, fmt, stream);
    }
};

// Exercise both load paths on identical bytes, independently of the YAML shapes.
void check_fp8_loads(bench::Suite& b) {
    constexpr int m = 32, n = 16, k = 64;
    Operand x(m, k, Quant::FP8, 53, 1.f, b.stream), w(n, k, Quant::FP8, 59, .125f, b.stream);
    const auto a = x.decode_cpu(b.stream), weight = w.decode_cpu(b.stream);
    std::vector<float> expected(m * n);
    tf::ref::linear(a.data(), weight.data(), expected.data(), m, n, k);
    bench::Buffer<half> y(m * n);
    bench::Buffer<std::uint8_t> shifted(m * k + 1);
    auto check = [&](const char* label, const std::uint8_t* xp, const std::uint8_t* wp) {
        CUDA_CHECK(cudaMemsetAsync(y.data(), 0xff, y.size() * sizeof(half), b.stream));
        tf::mma_linear(xp, x.scales.data(), wp, w.scales.data(), y.data(), m, n, k,
                       Quant::FP8, b.stream);
        bench::check(label, y.download(b.stream), expected, .001f, .002f);
    };
    check("FP8 aligned", x.packed.data(), w.packed.data());
    auto shift = [&](const Operand& operand) {
        CUDA_CHECK(cudaMemcpyAsync(shifted.data() + 1, operand.packed.data(), operand.packed.size(),
                                   cudaMemcpyDeviceToDevice, b.stream));
        return shifted.data() + 1;
    };
    check("FP8 unaligned X", shift(x), w.packed.data());
    check("FP8 unaligned W", x.packed.data(), shift(w));
}

void run_shape(bench::Suite& b, Quant fmt, int m, int n, int k) {
    const std::string op = fmt == Quant::Int8 ? "mma_int8" : "mma_fp8";
    const std::string shape = "M=" + std::to_string(m) + " N=" + std::to_string(n) +
                              " K=" + std::to_string(k);
    Operand x(m, k, fmt, 53, 1.f, b.stream), w(n, k, fmt, 59, 1.f / std::sqrt(float(k)), b.stream);
    auto a = x.decode_cpu(b.stream);
    auto weight = w.decode_cpu(b.stream);
    std::vector<float> expected(std::size_t(m) * n);
    tf::ref::linear(a.data(), weight.data(), expected.data(), m, n, k);
    bench::Buffer<half> y(expected.size());
    auto test = [&](const std::string& variant, auto fn) {
        CUDA_CHECK(cudaMemsetAsync(y.data(), 0xff, y.size() * sizeof(half), b.stream));
        fn();
        bench::check(op + "/" + variant + " " + shape, y.download(b.stream), expected, .001f, .002f);
        b.measure(op, variant, shape, fn);
    };
    const bool aligned = fmt == Quant::FP8 && tf::mma_layout::can_load_words(
        x.packed.data(), w.packed.data(), m, n, k);
    test(aligned ? "m16n8k32_aligned" : "m16n8k32", [&] {
        tf::mma_linear(x.packed.data(), x.scales.data(), w.packed.data(), w.scales.data(),
                       y.data(), m, n, k, fmt, b.stream);
    });
    if (fmt == Quant::Int8)
        test("dp4a", [&] {
            tf::w8a8_linear(x.packed.data(), x.scales.data(), w.packed.data(), w.scales.data(),
                            y.data(), m, n, k, k, b.stream);
        });

    // Explicit unpacking rounds both operands to FP16 before GEMM.
    a = bench::to_float(bench::to_half(a));
    weight = bench::to_float(bench::to_half(weight));
    tf::ref::linear(a.data(), weight.data(), expected.data(), m, n, k);
    if (fmt == Quant::FP8) {
        x.unpack(b.stream);
        w.unpack(b.stream);
        test("predecoded_fp16_cublas", [&] {
            tf::linear(b.handle, x.dense.data(), w.dense.data(), y.data(), m, n, k, b.stream);
        });
    }
    test("unpack_both_cublas_fp16", [&] {
        x.unpack(b.stream);
        w.unpack(b.stream);
        tf::linear(b.handle, x.dense.data(), w.dense.data(), y.data(), m, n, k, b.stream);
    });
}

}  // namespace

int main(int argc, char** argv) {
    return cuops::bench::run(argc, argv, [](cuops::bench::Suite& b, const cuops::Cases& inputs) {
        for (auto fmt : {Quant::Int8, Quant::FP8}) {
            if (!tf::mma_supported(fmt)) {
                if (fmt == Quant::Int8)
                    throw std::runtime_error("missing SM80+ INT8 MMA image; check build target");
                std::fprintf(stderr, "SKIP m16n8k32 FP8 on SM%d%d (needs SM89+ image and CUDA 12.4+)\n",
                             b.device.major, b.device.minor);
                continue;
            }
            if (fmt == Quant::FP8 && &inputs == &b.config.quick) check_fp8_loads(b);
            for (auto [m, n, k] : inputs.mma) run_shape(b, fmt, m, n, k);
        }
    });
}
