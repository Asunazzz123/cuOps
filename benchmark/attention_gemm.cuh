#pragma once
#include "bench.cuh"
#include "cuops/kernels.hpp"
#include "cuops/attention_shape.hpp"
#include "cuops/ops/attention.h"
#include "cuops/ops/gemm.h"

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

enum class GemmBackend { Custom, Cublas };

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

    void multiply(GemmBackend backend, const tf::GemmBatch& g) {
        if (backend == GemmBackend::Custom) {
            tf::custom_gemm(g, suite.stream);
            return;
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
        qk = {p, p + count, p + 2 * count, m, len, dim, ldq, ldkv, ldp,
              count, true, 1.0f / std::sqrt(float(dim)), CUDA_R_32F};
        pv = {p + 3 * count, p + 4 * count, p + 5 * count, m, dim, len, ldp, ldkv, ldq,
              count, false, 1.0f, CUDA_R_16F};
    }

    void run(GemmBackend backend) {
        constexpr int threads = kernels::elementwise_threads;
        {
            NvtxRange range(backend == GemmBackend::Custom ? "custom_gemm/QK" : "cuBLAS/QK");
            multiply(backend, qk);
        }
        if (s.causal && s.seq > 1) {
            causal_mask_kernel<<<s.rows, threads, 0, suite.stream>>>(scores, s.seq, s.heads, s.kv_len);
            CUDA_CHECK(cudaGetLastError());
        }
        tf::softmax(scores, s.rows, s.kv_len, suite.stream);
        cast_probs_kernel<<<tf::attn_detail::blocks(probs.size(), threads), threads, 0, suite.stream>>>(
            scores, probs.data(), probs.size());
        CUDA_CHECK(cudaGetLastError());
        NvtxRange range(backend == GemmBackend::Custom ? "custom_gemm/PV" : "cuBLAS/PV");
        multiply(backend, pv);
    }
};
}  // namespace cuops::bench
