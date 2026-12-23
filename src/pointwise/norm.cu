#include "row.cuh"
#include "cuops/ops/pointwise.h"
#include "cuops/primitives/reduction.cuh"
#include "cuda_check.cuh"
#include <cuda_fp16.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace cuops::tf {
namespace row_detail {

// One CTA owns a token. Fused mode stores the rounded residual stream and
// normalizes that exact value, so the split and fused paths agree at FP16.
template<bool Residual, bool Layer>
__global__ void norm(const half* x, const half* delta, const half* gamma, const half* beta,
                     half* residual, half* out, int cols, float eps) {
    const auto base = std::size_t(blockIdx.x) * cols;
    float mean = 0, sum = 0;
    if constexpr (Layer) {
        for (unsigned c = threadIdx.x; c < unsigned(cols); c += threads)
            mean += __half2float(x[base + c]);
        mean = primitives::block_reduce<threads, false>(mean) / cols;
    }
    for (unsigned c = threadIdx.x; c < unsigned(cols); c += threads) {
        half h = x[base + c];
        if constexpr (Residual) {
            h = __hadd(h, delta[base + c]);
            residual[base + c] = h;
        }
        const float v = __half2float(h) - mean;
        sum = fmaf(v, v, sum);
    }
    const float inv = rsqrtf(primitives::block_reduce<threads, false>(sum) / cols + eps);
    for (unsigned c = threadIdx.x; c < unsigned(cols); c += threads) {
        const float v = __half2float((Residual ? residual : x)[base + c]);
        const float shift = Layer ? __half2float(beta[c]) : 0.f;
        out[base + c] = __float2half_rn((v - mean) * inv * __half2float(gamma[c]) + shift);
    }
}

}  // namespace row_detail

void rms_norm(const half* x, const half* gamma, half* out, int rows, int cols,
              float eps, cudaStream_t stream) {
    row_detail::elements(rows, cols, x, out);
    if (!gamma || !(eps > 0 && std::isfinite(eps))) throw std::invalid_argument("invalid RMSNorm");
    row_detail::norm<false, false><<<rows, row_detail::threads, 0, stream>>>(
        x, nullptr, gamma, nullptr, nullptr, out, cols, eps);
    CUDA_CHECK(cudaGetLastError());
}

// residual may alias x. out must be a separate tensor.
void add_rms_norm(const half* x, const half* delta, const half* gamma,
                  half* residual, half* out, int rows, int cols, float eps, cudaStream_t stream) {
    row_detail::elements(rows, cols, x, out);
    if (!gamma || !delta || !residual || out == residual || !(eps > 0 && std::isfinite(eps)))
        throw std::invalid_argument("invalid Add+RMSNorm");
    row_detail::norm<true, false><<<rows, row_detail::threads, 0, stream>>>(
        x, delta, gamma, nullptr, residual, out, cols, eps);
    CUDA_CHECK(cudaGetLastError());
}

void layer_norm(const half* x, const half* gamma, const half* beta, half* out,
                int rows, int cols, float eps, cudaStream_t stream) {
    row_detail::elements(rows, cols, x, out);
    if (!gamma || !beta || !(eps > 0 && std::isfinite(eps))) throw std::invalid_argument("invalid LayerNorm");
    row_detail::norm<false, true><<<rows, row_detail::threads, 0, stream>>>(
        x, nullptr, gamma, beta, nullptr, out, cols, eps);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuops::tf
