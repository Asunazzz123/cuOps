#include "bench.cuh"
#include "cuops/ops/gemm.h"

#include <type_traits>

namespace bench = cuops::bench;
namespace tf = cuops::tf;

// Small multiples of 1/8 make the CPU reference and the GPU sums exact.
static std::vector<half> input(std::size_t count, unsigned seed) {
    auto x = bench::random_floats(count, seed);
    for (auto& value : x) value = std::round(value * 8) / 8;
    return bench::to_half(x);
}

template<class Output>
static void example(int m, int n, int k, bool transpose_b, int pad) {
    constexpr int batches = 2;
    constexpr float alpha = 0.5f;
    constexpr bool fp32 = std::is_same_v<Output, float>;
    const int lda = k + pad, ldb = (transpose_b ? k : n) + pad, ldc = n + pad;
    const int na = m * lda, nb = (transpose_b ? n : k) * ldb, nc = m * ldc;
    const auto a = input(batches * na, 1);
    const auto b = input(batches * nb, 2);
    // Unwritten padding must retain the sentinel.
    std::vector<Output> expected(batches * nc, static_cast<Output>(-123.0f));
    const auto sentinel = expected;
    bench::Buffer<half> da(a.size()), db(b.size());
    bench::Buffer<Output> dc(expected.size());
    da.upload(a, nullptr);
    db.upload(b, nullptr);
    dc.upload(expected, nullptr);

    std::vector<void*> ptrs(3 * batches);
    for (int h = 0; h < batches; ++h) {
        ptrs[h] = da.data() + h * na;
        ptrs[batches + h] = db.data() + h * nb;
        ptrs[2 * batches + h] = dc.data() + h * nc;
    }
    bench::Buffer<void*> device_ptrs(ptrs.size());
    device_ptrs.upload(ptrs, nullptr);
    auto p = device_ptrs.data();
    const tf::GemmBatch g{p, p + batches, p + 2 * batches, m, n, k, lda, ldb, ldc,
                          batches, transpose_b, alpha, fp32 ? CUDA_R_32F : CUDA_R_16F,
                          (na | nb | nc) % 8 == 0};
    tf::thread_tiled_gemm(g, nullptr);

    for (int h = 0; h < batches; ++h) {
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                float sum = 0;
                for (int d = 0; d < k; ++d) {
                    const int index = transpose_b ? j * ldb + d : d * ldb + j;
                    sum += float(a[h * na + i * lda + d]) * float(b[h * nb + index]);
                }
                expected[h * nc + i * ldc + j] = static_cast<Output>(alpha * sum);
            }
        }
    }
    const std::string label = std::string(transpose_b ? "A*B^T" : "A*B") +
        (fp32 ? " FP32" : " FP16") + " M=" + std::to_string(m) +
        " N=" + std::to_string(n) + " K=" + std::to_string(k);
    bench::check("thread_tile " + label, dc.download(nullptr), expected, 0, 0);
    dc.upload(sentinel, nullptr);
    tf::thread_tiled_gemm(g, nullptr, true);
    bench::check("thread_tile_vectorized " + label, dc.download(nullptr), expected, 0, 0);
    bench::Buffer<float> scratch(batches * 8 * 4 * 128);
    for (const auto algo : {tf::GemmAlgo::Wmma, tf::GemmAlgo::Mma, tf::GemmAlgo::Mma32,
                            tf::GemmAlgo::BlockReduce, tf::GemmAlgo::SplitK8, tf::GemmAlgo::Auto}) {
        dc.upload(sentinel, nullptr);
        tf::optimized_gemm(g, nullptr, algo, scratch.data(), scratch.size());
        bench::check("optimized " + label, dc.download(nullptr), expected, 0, 0);
    }
    dc.upload(sentinel, nullptr);
    tf::custom_gemm(g, nullptr);
    bench::check("no workspace " + label, dc.download(nullptr), expected, 0, 0);
}

int main() try {
    example<float>(64, 64, 16, false, 0);  // One full tile.
    example<half>(65, 71, 23, true, 0);   // Odd row strides and unaligned second batch.
    example<float>(65, 73, 25, false, 0); // Vector prefix and a one-element tail.
    example<float>(67, 83, 35, true, 3);   // QK: partial M, N and K tiles.
    example<half>(67, 83, 35, false, 3);   // PV: strided output and FP16 cast.
    example<half>(4, 128, 257, false, 0);  // Grouped decode.
    example<half>(1, 1, 1, true, 1);
    example<float>(32, 32, 32, true, 8);
    example<float>(128, 128, 64, true, 8);
    example<half>(128, 64, 128, false, 8);
    example<float>(4, 256, 128, true, 8);
    example<half>(4, 128, 2048, false, 8);
    example<half>(4, 128, 4096, false, 0);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
