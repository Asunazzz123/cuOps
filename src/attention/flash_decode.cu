#include "cuops/kernels.hpp"
#include "cuops/ops/attention.h"
#include "cuops/attention_shape.hpp"
#include "cuops/arch/mma.cuh"
#include "cuops/primitives/online_softmax.cuh"
#include "cuops/primitives/reduction.cuh"
#include "cuda_check.cuh"

#include <algorithm>
#include <cstdint>

namespace cuops::tf {
namespace {
constexpr int heads_per_cta = 4, tile = 64, threads = 128, max_splits = 32;
using Scores = float[heads_per_cta][tile];

// Four query heads with D=128. A warp computes 16 keys x 4 heads. The
// reduction-axis permutation is identical for the two operands. Mask the
// last tile on load so a short split never reads past the cache.
__device__ void scores_mma(const half* q, const half* k, std::size_t stride,
                           int valid, float scale, Scores& scores) {
    const int lane = threadIdx.x % 32, pair = lane % 4;
    const int j = (threadIdx.x / 32) * 16 + lane / 4;
    float c[4] = {};
#pragma unroll
    for (int d = 0; d < 128; d += 32) {
        const int col = d + pair * 8;
        const uint4 a = j < valid ? *reinterpret_cast<const uint4*>(k + j*stride + col) : uint4{};
        const uint4 b = j+8 < valid ? *reinterpret_cast<const uint4*>(k + (j+8)*stride + col) : uint4{};
        const uint4 x = *reinterpret_cast<const uint4*>(q + (lane/4 % 4)*128 + col);
        arch::mma_16x8x16(make_uint4(a.x,b.x,a.y,b.y), make_uint2(x.x,x.y), c);
        arch::mma_16x8x16(make_uint4(a.z,b.z,a.w,b.w), make_uint2(x.z,x.w), c);
    }
    if (pair < 2) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            scores[2*pair + i%2][j + 8*(i/2)] = scale*c[i];
    }
}

// Arbitrary group and dimension tails. Reuse each key for all active heads.
__device__ void scores_simt(const half* q, const half* k, std::size_t stride, int valid,
                            int active, int dim, float scale, Scores& scores) {
    const int lane = threadIdx.x % 32;
    for (int j = threadIdx.x / 32; j < valid; j += threads / 32) {
        float dot[heads_per_cta] = {};
        for (int d = lane; d < dim; d += 32) {
            const float key = float(k[j*stride + d]);
#pragma unroll
            for (int h = 0; h < heads_per_cta; ++h)
                if (h < active) dot[h] += key * float(q[h*dim + d]);
        }
        for (int h = 0; h < active; ++h) {
            const float value = primitives::warp_reduce<false>(dot[h]);
            if (!lane) scores[h][j] = value * scale;
        }
    }
}

// Each CTA owns one KV split and up to four consecutive queries sharing K/V.
// Warps normalize heads independently. Threads own output columns across tiles.
template<bool MMA, int Columns>
__global__ void gqa_split_kernel(const half* q, const half* k, const half* v, half* out,
                                 float* scratch, attn_detail::Shape s) {
    const int group = s.heads / s.kv_heads;
    const int packs = (group-1) / heads_per_cta + 1;
    const int bh = blockIdx.x / packs, offset = blockIdx.x % packs * heads_per_cta;
    const int batch = bh / s.kv_heads, kv = bh % s.kv_heads;
    const int row = bh * group + offset;
    const int active = MMA ? heads_per_cta : min(heads_per_cta, group - offset);
    const int dim = MMA ? 128 : s.dim;
    const auto stride = std::size_t(s.kv_heads)*dim;
    const auto base = (std::size_t(batch)*s.capacity*s.kv_heads + kv)*dim;
    const unsigned begin = std::size_t(s.kv_len)*blockIdx.y / gridDim.y;
    const unsigned end = std::size_t(s.kv_len)*(blockIdx.y+1) / gridDim.y;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const float scale = rsqrtf(float(dim));
    q += std::size_t(row)*dim;

    __shared__ Scores scores;
    __shared__ float rescale[heads_per_cta], norm[heads_per_cta];
    primitives::OnlineNormalizer state{-CUDART_INF_F, 0.f};
    float acc[Columns][heads_per_cta] = {};
    for (unsigned t = begin; t < end; t += tile) {
        const int valid = min(unsigned(tile), end-t);
        const auto pos = base + t*stride;
        if constexpr (MMA) scores_mma(q, k+pos, stride, valid, scale, scores);
        else scores_simt(q, k+pos, stride, valid, active, dim, scale, scores);
        __syncthreads();

        if (warp < active) {
            const float a = lane < valid ? scores[warp][lane] : -CUDART_INF_F;
            const float b = lane+32 < valid ? scores[warp][lane+32] : -CUDART_INF_F;
            const float factor = state.advance(primitives::warp_reduce<true>(fmaxf(a,b)));
            const float pa = state.weight(a), pb = state.weight(b);
            state.sum += primitives::warp_reduce<false>(pa+pb);
            scores[warp][lane] = pa;
            scores[warp][lane+32] = pb;
            if (!lane) {
                rescale[warp] = factor;
                norm[warp] = state.sum;
            }
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < Columns; ++c) {
            const int d = threadIdx.x + c*threads;
            if (d >= dim) continue;
#pragma unroll
            for (int h = 0; h < heads_per_cta; ++h)
                if (h < active) acc[c][h] *= rescale[h];
#pragma unroll 8
            for (int j = 0; j < valid; ++j) {
                const float val = float(v[pos + j*stride + d]);
#pragma unroll
                for (int h = 0; h < heads_per_cta; ++h)
                    if (h < active) acc[c][h] += scores[h][j] * val;
            }
        }
        // All readers must finish before the next tile reuses scores.
        __syncthreads();
    }

    // Scratch layout [batch, heads, splits, dim+2] = (numerator, max, sum).
    if (gridDim.y > 1 && warp < active && !lane) {
        auto* dst = scratch + (std::size_t(row+warp)*gridDim.y + blockIdx.y)*(dim+2);
        dst[dim] = state.peak;
        dst[dim+1] = state.sum;
    }
    for (int h = 0; h < active; ++h) {
#pragma unroll
        for (int c = 0; c < Columns; ++c) {
            const int d = threadIdx.x + c*threads;
            if (d >= dim) continue;
            if (gridDim.y == 1)
                out[std::size_t(row+h)*dim+d] = __float2half_rn(acc[c][h] / norm[h]);
            else
                scratch[(std::size_t(row+h)*gridDim.y + blockIdx.y)*(dim+2)+d] = acc[c][h];
        }
    }
}

// Merge unnormalized numerators and denominators at the global row maximum.
__global__ void gqa_merge_kernel(const float* scratch, half* out, int splits, int dim) {
    __shared__ float weight[max_splits];
    const auto* src = scratch + std::size_t(blockIdx.x)*splits*(dim+2);
    if (threadIdx.x < 32) {
        const int i = threadIdx.x, stat = i*(dim+2) + dim;
        const float peak = i < splits ? src[stat] : -CUDART_INF_F;
        const float factor = expf(peak - primitives::warp_reduce<true>(peak));
        const float sum = primitives::warp_reduce<false>(i < splits ? factor*src[stat+1] : 0.f);
        weight[i] = factor / sum;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < dim; d += threads) {
        float value = 0;
        for (int i = 0; i < splits; ++i) value += weight[i]*src[i*(dim+2)+d];
        out[std::size_t(blockIdx.x)*dim+d] = __float2half_rn(value);
    }
}
}  // namespace

int flash_decode_splits(int batch, int heads, int kv_heads, int kv_len) {
    attn_detail::rows(batch, 1, heads, 1);
    attn_detail::require(kv_heads > 0 && heads % kv_heads == 0 && kv_len > 0,
                         "invalid flash decode head grouping or length");
    if constexpr (kernels::flash_decode_splits > 0)
        return std::min(kernels::flash_decode_splits, kv_len);
    const int groups = batch*kv_heads*((heads/kv_heads-1)/heads_per_cta + 1);
    // Target a device-specific CTA count. More splits enlarge
    // both the FP32 scratch and the merge without improving KV reuse.
    const int budget = std::clamp(kernels::flash_decode_target_ctas / groups, 1, max_splits);
    return std::clamp(kv_len / tile, 1, budget);
}

std::size_t flash_decode_workspace_floats(int batch, int heads, int dim, int splits) {
    const int rows = attn_detail::rows(batch, 1, heads, dim);
    attn_detail::require(splits > 0 && splits <= max_splits, "invalid flash decode split count");
    return splits == 1 ? 0 : std::size_t(rows)*splits*(dim+2);
}

void flash_decode(const half* q, const half* k, const half* v, half* out,
                  int batch, int kv_len, int heads, int kv_heads, int dim,
                  FlashDecodeWorkspace ws, cudaStream_t stream, int capacity) {
    const auto s = attn_detail::shape(q,k,v,out,batch,1,kv_len,heads,kv_heads,dim,true,capacity);
    const auto need = flash_decode_workspace_floats(batch, heads, dim, ws.splits);
    attn_detail::require(ws.splits <= kv_len && (!need || (ws.data && ws.floats >= need)),
                         "invalid flash decode workspace or empty split");
    const int group = heads/kv_heads;
    const dim3 grid(batch*kv_heads*((group-1)/heads_per_cta+1), ws.splits);
    const bool aligned = ((reinterpret_cast<std::uintptr_t>(q) |
                           reinterpret_cast<std::uintptr_t>(k)) & 15) == 0;
    if (dim == 128 && group % heads_per_cta == 0 && aligned)
        gqa_split_kernel<true,1><<<grid,threads,0,stream>>>(q,k,v,out,ws.data,s);
    else if (dim <= 128)
        gqa_split_kernel<false,1><<<grid,threads,0,stream>>>(q,k,v,out,ws.data,s);
    else
        gqa_split_kernel<false,2><<<grid,threads,0,stream>>>(q,k,v,out,ws.data,s);
    CUDA_CHECK(cudaGetLastError());
    if (ws.splits > 1) {
        gqa_merge_kernel<<<s.rows,threads,0,stream>>>(ws.data,out,ws.splits,dim);
        CUDA_CHECK(cudaGetLastError());
    }
}
}  // namespace cuops::tf
