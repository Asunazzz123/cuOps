#include "bench.cuh"
#include "cuops/fp4_layout.hpp"
#include "cuops/ops/fp4_sm120a.h"
#include "cuops/linear_ref.hpp"

namespace {
namespace bench = cuops::bench;
namespace fp4 = cuops::tf::fp4;

struct DeviceOperand {
    bench::Buffer<fp4::Word> data, scales;

    DeviceOperand(const fp4::Operand& a, cudaStream_t stream)
        : data(a.data.size()), scales(a.scales.size()) {
        data.upload(a.data, stream);
        scales.upload(a.scales, stream);
    }
    fp4::View view() const { return {data.data(), scales.data()}; }
};

fp4::Operand make_input(int rows, int k, unsigned seed) {
    // Distinct group amplitudes expose scale-byte and donor-lane swaps.
    auto x = bench::random_floats(std::size_t(rows) * k, seed);
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] *= float(1 + (i / 16 + 3 * (i / k) + seed) % 11) / 12;
    return fp4::pack(x, rows, k);
}

void run_shape(bench::Suite& b, int m, int n, int k) {
    const auto s = b.stream;
    const std::string shape = "M=" + std::to_string(m) + " N=" + std::to_string(n) +
                              " K=" + std::to_string(k) + " G=16";
    const auto x = make_input(m, k, 5), w = make_input(n, k, 41);
    const auto xf = fp4::unpack(x), wf = fp4::unpack(w);
    std::vector<float> expected(std::size_t(m) * n);
    cuops::tf::ref::linear(xf.data(), wf.data(), expected.data(), m, n, k);
    DeviceOperand dx(x, s), dw(w, s);
    bench::Buffer<half> hx(xf.size()), hw(wf.size());
    bench::Buffer<float> dy(expected.size());
    auto unpack = [&] {
        fp4::decode(dx.view(), hx.data(), m, k, s);
        fp4::decode(dw.view(), hw.data(), n, k, s);
    };
    unpack();
    bench::check("FP4 decoded X", hx.download(s), xf, 0, 0);
    bench::check("FP4 decoded W", hw.download(s), wf, 0, 0);
    const float alpha = 1, beta = 0;
    auto gemm = [&] {
        // X[M,K] @ W[N,K]^T. Preserve FP32 output in both implementations.
        bench::blas_check(cublasGemmEx(
            b.handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha,
            hw.data(), CUDA_R_16F, k, hx.data(), CUDA_R_16F, k, &beta,
            dy.data(), CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    };
    auto test = [&](const std::string& variant, auto fn) {
        CUDA_CHECK(cudaMemsetAsync(dy.data(), 0xff, dy.size() * sizeof(float), s));
        fn();
        bench::check(variant + " " + shape, dy.download(s), expected, 2.e-4f, 1.e-4f);
        b.measure("block_fp4", variant, shape, fn);
    };
    // All three use identical quantized operands. Offline CPU calibration and
    // transfers are excluded. Only the second row pays for FP16 materialization.
    test("predecoded_fp16_cublas", gemm);
    test("decode_both_cublas", [&] { unpack(); gemm(); });
    test("sm120a_mma_16x8x64", [&] {
        fp4::linear(dx.view(), dw.view(), dy.data(), m, n, k, s);
    });
}
}  // namespace

int main(int argc, char** argv) {
    return cuops::bench::run(argc, argv, [](cuops::bench::Suite& b) {
        if (b.device.major != 12 || b.device.minor != 0)
            throw std::runtime_error("this FP4 executable requires a compute capability 12.0 GPU");
        run_shape(b, 16, 8, 64);
        run_shape(b, 48, 24, 192);
        if (!b.quick) run_shape(b, 128, 1024, 1024);
    });
}
