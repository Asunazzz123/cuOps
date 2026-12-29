#pragma once
#include "bench.cuh"
#include "cuops/kernels.hpp"
#include "cuops/attention_shape.hpp"
#include "cuops/ops/attention.h"
#include "cuops/ops/gemm.h"
#include "cuops/primitives/reduction.cuh"

#include <math_constants.h>

namespace cuops::bench {

static __global__ void causal_mask_kernel(float* scores, int seq, int heads, int len) {
    const unsigned row = blockIdx.x;
    const int visible = len - seq + (row / heads) % seq + 1;
    for (unsigned j = visible + threadIdx.x; j < unsigned(len); j += blockDim.x)
        scores[std::size_t(row) * len + j] = -CUDART_INF_F;
}

static __global__ void cast_probs_kernel(const float* scores, half* probs, std::size_t n) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) probs[i] = __float2half_rn(scores[i]);
}

// Keep the row in registers. Short rows use a warp, long rows a whole CTA.
template<int Length>
static __global__ void masked_softmax_half(const float* scores, half* probs, int rows,
                                            int seq, int heads, bool causal) {
    constexpr int width = Length <= 256 ? 32 : 256;
    constexpr int items = Length / width;
    const unsigned row = blockIdx.x * (blockDim.x / width) + threadIdx.x / width;
    if (row >= unsigned(rows)) return;
    const int visible = causal ? Length - seq + (row / heads) % seq + 1 : Length;
    const int lane = threadIdx.x % width;
    const auto base = std::size_t(row) * Length + lane;
    float x[items], peak = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < items; ++i) {
        x[i] = lane + i*width < visible ? scores[base + i*width] : -CUDART_INF_F;
        peak = fmaxf(peak, x[i]);
    }
    if constexpr (width == 32) peak = tf::primitives::warp_reduce<true>(peak);
    else peak = tf::primitives::block_reduce<width,true>(peak);
    float sum = 0;
#pragma unroll
    for (int i = 0; i < items; ++i) {
        x[i] = peak == -CUDART_INF_F ? 0.f : expf(x[i] - peak);
        sum += x[i];
    }
    if constexpr (width == 32) sum = tf::primitives::warp_reduce<false>(sum);
    else sum = tf::primitives::block_reduce<width,false>(sum);
    const float inv = sum > 0 ? 1.f / sum : 0.f;
#pragma unroll
    for (int i = 0; i < items; ++i)
        probs[base + i*width] = __float2half_rn(x[i]*inv);
}

enum class GemmBackend { Baseline, ThreadTile, ThreadTileVectorized, Wmma, Mma, Mma32, BlockReduce, SplitK8, Custom, Cublas };

// Both backends see the same row-major views. Each prefill GEMM processes one
// query head across S tokens. For decode, combine all queries sharing a KV
// head into one GEMM. No replication or transpose of the KV cache is needed.
class GemmAttention {
    Suite& suite;
    tf::attn_detail::Shape s;
    float* scores;
    Buffer<half> probs;
    Buffer<void*> ptrs;
    tf::GemmBatch qk, pv;

    void multiply(GemmBackend backend, const tf::GemmBatch& g, float* scratch = nullptr) {
        // PV can recycle the score buffer after the probability cast on this stream.
        auto optimized = [&](tf::GemmAlgo algo) {
            tf::optimized_gemm(g, suite.stream, algo, scratch, scratch ? probs.size() : 0);
        };
        switch (backend) {
        case GemmBackend::Baseline: return tf::baseline_gemm(g, suite.stream);
        case GemmBackend::ThreadTile: return tf::thread_tiled_gemm(g, suite.stream);
        case GemmBackend::ThreadTileVectorized: return tf::thread_tiled_gemm(g, suite.stream, true);
        case GemmBackend::Wmma: return optimized(tf::GemmAlgo::Wmma);
        case GemmBackend::Mma: return optimized(tf::GemmAlgo::Mma);
        case GemmBackend::Mma32: return optimized(tf::GemmAlgo::Mma32);
        case GemmBackend::BlockReduce: return optimized(tf::GemmAlgo::BlockReduce);
        case GemmBackend::SplitK8: return optimized(tf::GemmAlgo::SplitK8);
        case GemmBackend::Custom: return optimized(tf::GemmAlgo::Auto);
        case GemmBackend::Cublas: break;
        }
        // cuBLAS uses column-major storage. Compute C^T = op(B)^T A^T.
        const float zero = 0;
        blas_check(cublasGemmBatchedEx(suite.handle,
            g.transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
            g.n, g.m, g.k, &g.alpha, g.b, CUDA_R_16F, g.ldb, g.a, CUDA_R_16F, g.lda,
            &zero, g.c, g.output_type, g.ldc, g.batch_count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }

public:
    GemmAttention(Suite& b, half* q, half* k, half* v, half* out, float* workspace,
                  int batch, int seq, int len, int h, int kv, int dim, bool causal, int capacity)
        : suite(b), s(tf::attn_detail::shape(q, k, v, out, batch, seq, len, h, kv, dim,
                                             causal, capacity)),
          scores(workspace), probs(std::size_t(s.rows) * len),
          ptrs(std::size_t(6) * batch * (seq == 1 ? kv : h)) {
        const int group = h / kv;
        const int count = batch * (seq == 1 ? kv : h);
        const int m = seq == 1 ? group : seq;
        const int ldq = seq == 1 ? dim : h * dim;
        const int ldp = seq == 1 ? len : h * len;
        const int ldkv = kv * dim;
        std::vector<void*> host(ptrs.size());
        for (int i = 0; i < count; ++i) {
            const int head = seq == 1 ? i * group : i;
            const auto row = std::size_t(head / h) * seq * h + head % h;
            const auto key = (std::size_t(head / h) * s.capacity * kv + head % h / group) * dim;
            host[i]             = q + row * dim;
            host[count + i]     = k + key;
            host[2 * count + i] = scores + row * len;
            host[3 * count + i] = probs.data() + row * len;
            host[4 * count + i] = v + key;
            host[5 * count + i] = out + row * dim;
        }
        ptrs.upload(host, b.stream);
        auto p = ptrs.data();
        // cudaMalloc bases and all head offsets must preserve vector alignment.
        const bool aligned = (dim % 8 == 0 && len % 8 == 0);
        qk = {p, p + count, p + 2 * count, m, len, dim, ldq, ldkv, ldp,
              count, true, 1.0f / std::sqrt(float(dim)), CUDA_R_32F, aligned};
        pv = {p + 3 * count, p + 4 * count, p + 5 * count, m, dim, len, ldp, ldkv, ldq,
              count, false, 1.0f, CUDA_R_16F, aligned};
    }

    void run_qk(GemmBackend backend) {
        NvtxRange range(backend == GemmBackend::Cublas ? "cuBLAS/QK" : "custom_gemm/QK");
        multiply(backend, qk);
    }

    void run_pv(GemmBackend backend) {
        NvtxRange range(backend == GemmBackend::Cublas ? "cuBLAS/PV" : "custom_gemm/PV");
        multiply(backend, pv, scores);
    }

    template<int Length>
    void normalize() {
        constexpr int rows_per_block = Length <= 256 ? 4 : 1;
        masked_softmax_half<Length><<<(s.rows - 1) / rows_per_block + 1,
            rows_per_block == 4 ? 128 : 256, 0, suite.stream>>>(
                scores, probs.data(), s.rows, s.seq, s.heads, s.causal && s.seq > 1);
        CUDA_CHECK(cudaGetLastError());
    }

    void run(GemmBackend backend, bool fuse = false) {
        constexpr int threads = kernels::elementwise_threads;
        run_qk(backend);
        if (fuse) {
            switch (s.kv_len) {
            case 128: normalize<128>(); break;
            case 256: normalize<256>(); break;
            case 2048: normalize<2048>(); break;
            case 4096: normalize<4096>(); break;
            default: throw std::invalid_argument("unsupported fused softmax length");
            }
            return run_pv(backend);
        }
        if (s.causal && s.seq > 1) {
            causal_mask_kernel<<<s.rows, threads, 0, suite.stream>>>(scores, s.seq, s.heads, s.kv_len);
            CUDA_CHECK(cudaGetLastError());
        }
        tf::softmax(scores, s.rows, s.kv_len, suite.stream);
        cast_probs_kernel<<<tf::attn_detail::blocks(probs.size(), threads), threads, 0, suite.stream>>>(
            scores, probs.data(), probs.size());
        CUDA_CHECK(cudaGetLastError());
        run_pv(backend);
    }
};
}  // namespace cuops::bench
