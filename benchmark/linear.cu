#include "bench.cuh"
#include "cuops/linear_ref.hpp"
#include "cuops/ops/linear.h"

#ifdef CUOPS_HAS_CUTLASS
#include <cutlass/gemm/device/gemm.h>
#endif

namespace {

namespace bench = cuops::bench;
namespace tf = cuops::tf;

#ifdef CUOPS_HAS_CUTLASS
// CUTLASS 2.x device API, retained in 4.2.1. Use an SM80 TensorOp schedule
// on both targets. This is an aligned Ampere baseline, not an SM100 kernel.
void cutlass_gemm(const half* x, const half* w, half* y,
                  int m, int n, int k, cudaStream_t stream) {
    using F16 = cutlass::half_t;
    using Row = cutlass::layout::RowMajor;
    using Gemm = cutlass::gemm::device::Gemm<
        F16, Row, F16, cutlass::layout::ColumnMajor, F16, Row, float,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<64, 64, 32>,
        cutlass::gemm::GemmShape<32, 32, 32>,
        cutlass::gemm::GemmShape<16, 8, 16>,
        cutlass::epilogue::thread::LinearCombination<F16, 8, float, float>,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 3>;
    auto* out = reinterpret_cast<F16*>(y);
    Gemm::Arguments args({m, n, k},
                         {reinterpret_cast<const F16*>(x), k},
                         {reinterpret_cast<const F16*>(w), k},
                         {out, n}, {out, n}, {1.f, 0.f});
    if (Gemm::can_implement(args) != cutlass::Status::kSuccess)
        throw std::runtime_error("CUTLASS rejected aligned FP16 GEMM");
    Gemm gemm;
    if (gemm(args, nullptr, stream) != cutlass::Status::kSuccess)
        throw std::runtime_error("CUTLASS GEMM failed");
}
#endif

// Quantize the *inputs* to storage precision before computing the independent
// CPU reference. This isolates implementation errors from numeric format error.
template<class T>
void upload(bench::Buffer<T>& dst, std::vector<float>& values, cudaStream_t stream) {
    std::vector<T> storage(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        storage[i] = static_cast<T>(values[i]);
        values[i] = static_cast<float>(storage[i]);
    }
    dst.upload(storage, stream);
}

template<class T>
void run_projection(bench::Suite& b, int m, int n, int k) {
    const std::string shape = "M=" + std::to_string(m) + " N=" + std::to_string(n) +
                              " K=" + std::to_string(k);
    auto x = bench::random_floats(std::size_t(m) * k, 19);
    auto w = bench::random_floats(std::size_t(n) * k, 27, 1.f / std::sqrt(float(k)));
    std::vector<float> expected(std::size_t(m) * n);
    bench::Buffer<T> dx(x.size()), dw(w.size()), dy(expected.size());
    upload(dx, x, b.stream);
    upload(dw, w, b.stream);
    tf::ref::linear(x.data(), w.data(), expected.data(), m, n, k);

    constexpr bool fp32 = std::is_same_v<T, float>;
    constexpr bool bf16 = std::is_same_v<T, __nv_bfloat16>;
    constexpr float atol = fp32 ? 1.e-5f : bf16 ? 2.e-3f : 1.e-3f;
    constexpr float rtol = fp32 ? 1.e-5f : bf16 ? 5.e-3f : 2.e-3f;
    const auto test = [&](const std::string& op, const std::string& variant, auto launch) {
        // NaNs prevent partially written outputs from passing on stale values.
        CUDA_CHECK(cudaMemsetAsync(dy.data(), 0xff, dy.size() * sizeof(T), b.stream));
        launch();
        bench::check(op + "/" + variant + " " + shape, dy.download(b.stream), expected, atol, rtol);
        b.measure(op, variant, shape, launch);
    };
    auto gemm = [&] {
        tf::linear(b.handle, dx.data(), dw.data(), dy.data(), m, n, k, b.stream);
    };
    test("linear", fp32 ? "cublas_fp32" : bf16 ? "cublas_bf16" : "cublas_fp16", gemm);

    if constexpr (std::is_same_v<T, half>) {
        auto wmma = [&] {
            tf::linear_wmma(dx.data(), dw.data(), dy.data(), m, n, k, b.stream);
        };
        test("linear", "wmma_scalar", [&] {
            tf::linear_wmma(dx.data(), dw.data(), dy.data(), m, n, k, b.stream, false);
        });
        if (k % 8 == 0) test("linear", "wmma_async", wmma);
#ifdef CUOPS_HAS_CUTLASS
        if (n % 8 == 0 && k % 8 == 0)
            test("linear", "cutlass_sm80_fp16", [&] {
                cutlass_gemm(dx.data(), dw.data(), dy.data(), m, n, k, b.stream);
            });
#endif

        // Grouped-query example Q:K:V = 4:1:1. Compare exactly the same
        // [M,Q|K|V] output layout without counting any downstream unpacking.
        if (n % 48 == 0) {
            const int kv = n / 6;
            test("qkv", "three_gemms_fp16", [&] {
                auto slice = [&](int offset, int width) {
                    tf::linear(b.handle, dx.data(), dw.data() + std::size_t(offset) * k,
                               dy.data() + offset, m, width, k, b.stream, n);
                };
                slice(0, 4 * kv);
                slice(4 * kv, kv);
                slice(5 * kv, kv);
            });
            test("qkv", "packed_fp16", gemm);
        }

        auto bias = bench::random_floats(n, 31, 0.5f);
        bench::Buffer<T> db(n);
        upload(db, bias, b.stream);
        // Both check against the ideal FP32 epilogue. The split path incurs
        // one extra FP16 rounding at the materialized GEMM output.
        tf::ref::bias_gelu_inplace(expected.data(), bias.data(), m, n);
        test("linear_bias_gelu", "wmma_split", [&] {
            wmma();
            tf::bias_gelu_inplace(dy.data(), db.data(), m, n, b.stream);
        });
        test("linear_bias_gelu", "wmma_fused", [&] {
            tf::linear_bias_gelu_wmma(dx.data(), dw.data(), db.data(), dy.data(), m, n, k, b.stream);
        });
    }
}

void run_shape(bench::Suite& b, int m, int n, int k) {
    run_projection<half>(b, m, n, k);
    run_projection<__nv_bfloat16>(b, m, n, k);
    run_projection<float>(b, m, n, k);
}

}  // namespace

int main(int argc, char** argv) {
    return cuops::bench::run(argc, argv, [](cuops::bench::Suite& b) {
        run_shape(b, 1, 19, 37);   // partial M, N and K tiles, scalar fallback
        run_shape(b, 67, 96, 72);  // three K stages, aligned rows and padded edges
        if (!b.quick) {
            run_shape(b, 128, 1536, 1024);
            run_shape(b, 1, 6144, 4096);
        }
    });
}
