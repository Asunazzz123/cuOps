#include "cuops/kernels.hpp"
#include "cuops/ops/attention.h"
#include "cuops/attention_shape.hpp"
#include "cuops/primitives/online_softmax.cuh"
#include "cuops/primitives/reduction.cuh"
#include "cuda_check.cuh"

namespace cuops::tf {
namespace {
constexpr int threads = kernels::softmax_threads, items = kernels::softmax_items;

// One CTA per row, fixed storage even when the row spans many tiles.
__global__ void block_online_softmax_kernel(const float* x, float* out, int cols) {
    const auto row = std::size_t(blockIdx.x) * cols;
    primitives::OnlineNormalizer state{-CUDART_INF_F, 0.f};
    for (unsigned base = 0; base < unsigned(cols); base += threads * items) {
        float score[items], peak = -CUDART_INF_F;
#pragma unroll
        for (int i = 0; i < items; ++i) {
            const unsigned j = base + threadIdx.x + i * threads;
            score[i] = j < unsigned(cols) ? x[row + j] : -CUDART_INF_F;
            peak = fmaxf(peak, score[i]);
        }
        state.advance(primitives::block_reduce<threads, true>(peak));
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < items; ++i) sum += state.weight(score[i]);
        state.sum += primitives::block_reduce<threads, false>(sum);
    }
    const float inv = state.sum > 0.f ? 1.f / state.sum : 0.f;
    for (unsigned j = threadIdx.x; j < unsigned(cols); j += threads)
        out[row + j] = state.weight(x[row + j]) * inv;
}
}  // namespace

void block_online_softmax(const float* x, float* out, int count, int cols, cudaStream_t stream) {
    attn_detail::validate_softmax(x, count, cols);
    attn_detail::require(out != nullptr, "null softmax output");
    block_online_softmax_kernel<<<count, threads, 0, stream>>>(x, out, cols);
    CUDA_CHECK(cudaGetLastError());
}
}  // namespace cuops::tf
