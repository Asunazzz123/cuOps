#include "cuops/ops/gemm.h"
#include "cuda_check.cuh"

#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <mma.h>
#include <type_traits>

namespace cuops::tf {
namespace {
namespace wm = nvcuda::wmma;

// FP16 payloads, FP32 accumulators. All lanes in a warp participate.
__device__ __forceinline__ void mma(const uint4& a, const uint2& b, float (&c)[4]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ uint4 load_a(const half* p, int pitch, int lane) {
    uint4 a;
    const unsigned addr = __cvta_generic_to_shared(p + lane % 16 * pitch + lane / 16 * 8);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr));
    return a;
}

template<bool QK>
__device__ __forceinline__ uint2 load_b(const half* p, int pitch, int lane) {
    uint2 b;
    const unsigned addr = __cvta_generic_to_shared(p + (QK ? lane % 8 * pitch + (lane / 8 % 2) * 8
                                                           : lane % 16 * pitch));
    if constexpr (QK)
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b.x), "=r"(b.y) : "r"(addr));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b.x), "=r"(b.y) : "r"(addr));
    return b;
}

// Each warp computes 32x32. Pitch padding keeps adjacent 16-byte chunks
// on different banks. A and B form one async group for each K panel.
template<int BM, int BN, bool QK>
struct Panels {
    static constexpr int BK = 32, PA = BK + 8, PB = (QK ? BK : BN) + 8;
    static constexpr int threads = BM / 32 * (BN / 32) * 32;
    __align__(32) half a[BM][PA];
    __align__(32) half b[QK ? BN : BK][PB];

    __device__ void stage(const half* A, int lda, const half* B, int ldb, int k) {
#pragma unroll
        for (int i = threadIdx.x * 8; i < BM * BK; i += threads * 8) {
            const int r = i / BK, d = i % BK;
            __pipeline_memcpy_async(&a[r][d], A + std::size_t(r) * lda + k + d, 16);
        }
        constexpr int width = QK ? BK : BN;
#pragma unroll
        for (int i = threadIdx.x * 8; i < BN * BK; i += threads * 8) {
            const int r = i / width, d = i % width;
            __pipeline_memcpy_async(&b[r][d], B + std::size_t(r + (QK ? 0 : k)) * ldb
                                    + d + (QK ? k : 0), 16);
        }
        __pipeline_commit();
    }
};

template<bool QK, bool PTX, int BM, int BN>
__global__ void tensor_gemm(GemmBatch g) {
    using Panel = Panels<BM, BN, QK>;
    using Out = std::conditional_t<QK, float, half>;
    __shared__ Panel sm[2];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wr = warp / (BN / 32) * 32, wc = warp % (BN / 32) * 32;
    const std::size_t row = blockIdx.y * BM, col = blockIdx.x * BN;
    const auto* A = static_cast<const half*>(g.a[blockIdx.z]) + row * g.lda;
    const auto* B = static_cast<const half*>(g.b[blockIdx.z]) + (QK ? col * g.ldb : col);
    auto* C = static_cast<Out*>(g.c[blockIdx.z]) + (row + wr) * g.ldc + col + wc;
    [[maybe_unused]] float c[2][4][4] = {};
    [[maybe_unused]] wm::fragment<wm::accumulator, 16, 16, 16, float> w[2][2];
    if constexpr (!PTX) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) wm::fill_fragment(w[i][j], 0.f);
    }
    sm[0].stage(A, g.lda, B, g.ldb, 0);
    for (int k = 0; k < g.k; k += Panel::BK) {
        const int cur = k / Panel::BK % 2;
        __pipeline_wait_prior(0);
        __syncthreads();
        if (k + Panel::BK < g.k)
            sm[cur ^ 1].stage(A, g.lda, B, g.ldb, k + Panel::BK);
#pragma unroll
        for (int d = 0; d < Panel::BK; d += 16) {
            if constexpr (PTX) {
                uint4 a[2];
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    a[i] = load_a(&sm[cur].a[wr + 16 * i][d], Panel::PA, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int n = wc + 8 * j;
                    const auto b = load_b<QK>(&sm[cur].b[QK ? n : d][QK ? d : n], Panel::PB, lane);
#pragma unroll
                    for (int i = 0; i < 2; ++i) mma(a[i], b, c[i][j]);
                }
            } else {
                wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a[2];
                using Layout = std::conditional_t<QK, wm::col_major, wm::row_major>;
                wm::fragment<wm::matrix_b, 16, 16, 16, half, Layout> b[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int n = wc + 16 * i;
                    wm::load_matrix_sync(a[i], &sm[cur].a[wr + 16 * i][d], Panel::PA);
                    wm::load_matrix_sync(b[i], &sm[cur].b[QK ? n : d][QK ? d : n], Panel::PB);
                }
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j) wm::mma_sync(w[i][j], a[i], b[j], w[i][j]);
            }
        }
    }
    if constexpr (PTX) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    auto* dest = C + std::size_t(16*i + 8*h + lane/4)*g.ldc + 8*j + lane%4*2;
                    const float x = c[i][j][2*h] * g.alpha, y = c[i][j][2*h+1] * g.alpha;
                    if constexpr (QK) *reinterpret_cast<float2*>(dest) = make_float2(x, y);
                    else *reinterpret_cast<half2*>(dest) = __floats2half2_rn(x, y);
                }
    } else {
        __shared__ __align__(32) float scratch[Panel::threads / 32][256];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                wm::store_matrix_sync(scratch[warp], w[i][j], 16, wm::mem_row_major);
                __syncwarp();
#pragma unroll
                for (int e = lane; e < 256; e += 32)
                    C[std::size_t(i*16 + e/16)*g.ldc + j*16 + e%16] = Out(scratch[warp][e]*g.alpha);
                __syncwarp();
            }
    }
}

// Decode QK: form K * Q^T, with 16 keys per warp. Each group of four lanes
// loads a contiguous 32-half segment. Both operands use the same permutation
// of the reduction axis, so each uint4 feeds two MMA instructions.
__global__ void decode_qk(GemmBatch g) {
    const int lane = threadIdx.x % 32, row = lane / 4, pair = lane % 4;
    const int n = blockIdx.x * 64 + (threadIdx.x / 32) * 16;
    const auto* q = static_cast<const half*>(g.a[blockIdx.z]) + std::size_t(row % 4)*g.lda + pair*8;
    const auto* k = static_cast<const half*>(g.b[blockIdx.z]) + std::size_t(n+row)*g.ldb + pair*8;
    float c[4] = {};
#pragma unroll
    for (int d = 0; d < 128; d += 32) {
        const auto x = *reinterpret_cast<const uint4*>(k + d);
        const auto y = *reinterpret_cast<const uint4*>(k + 8ull*g.ldb + d);
        const auto z = *reinterpret_cast<const uint4*>(q + d);
        mma(make_uint4(x.x,y.x,x.y,y.y), make_uint2(z.x,z.y), c);
        mma(make_uint4(x.z,y.z,x.w,y.w), make_uint2(z.z,z.w), c);
    }
    if (pair < 2) {
        auto* out = static_cast<float*>(g.c[blockIdx.z]) + 2ull*pair*g.ldc + n + row;
        out[0] = g.alpha*c[0];
        out[g.ldc] = g.alpha*c[1];
        out[8] = g.alpha*c[2];
        out[g.ldc+8ull] = g.alpha*c[3];
    }
}

// Each V vector contributes to all four heads. Reduce partial sums in the
// block first, optionally split long K across blocks into FP32 workspace.
template<int Parts, int Groups, int Vec = 4>
__global__ void decode_pv(GemmBatch g, float* partial) {
    constexpr int width = 8*Vec;
    const int group = threadIdx.x / 8, col = blockIdx.x * width + (threadIdx.x % 8) * Vec;
    const auto* p = static_cast<const half*>(g.a[blockIdx.z]);
    const auto* v = static_cast<const half*>(g.b[blockIdx.z]);
    float acc[4][Vec] = {};
    const int chunk = g.k / Parts;
    const int start = blockIdx.y * chunk;
#pragma unroll 4
    for (int d = start + group; d < start + chunk; d += Groups) {
        const auto src = reinterpret_cast<const half2*>(v + std::size_t(d)*g.ldb + col);
        float2 vreg[Vec/2];
#pragma unroll
        for (int j = 0; j < Vec/2; ++j) vreg[j] = __half22float2(src[j]);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float x = float(p[std::size_t(r)*g.lda + d]);
#pragma unroll
            for (int j = 0; j < Vec/2; ++j) {
                acc[r][2*j] += x*vreg[j].x;
                acc[r][2*j+1] += x*vreg[j].y;
            }
        }
    }
    // Adjacent groups of eight lanes start eight banks apart.
    __shared__ float sums[Groups][4*width + 8];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int j = 0; j < Vec; ++j)
            sums[group][r*width + threadIdx.x % 8 + j*8] = acc[r][j];
    __syncthreads();
    if (threadIdx.x < 4*width) {
        const int r = threadIdx.x / width, t = threadIdx.x % width;
        const int n = blockIdx.x*width + t%8*Vec + t/8;
        float sum = 0;
#pragma unroll
        for (int i = 0; i < Groups; ++i) sum += sums[i][r*width + t];
        if constexpr (Parts == 1)
            static_cast<half*>(g.c[blockIdx.z])[std::size_t(r)*g.ldc + n] = __float2half_rn(g.alpha*sum);
        else
            partial[((blockIdx.z*Parts + blockIdx.y)*4 + r)*128 + n] = sum;
    }
}

template<int Parts>
__global__ void finish_pv(GemmBatch g, const float* partial) {
    const int r = blockIdx.x % 4, batch = blockIdx.x / 4;
    float sum = 0;
#pragma unroll
    for (int i = 0; i < Parts; ++i)
        sum += partial[((batch*Parts + i)*4 + r)*128 + threadIdx.x];
    static_cast<half*>(g.c[batch])[std::size_t(r)*g.ldc + threadIdx.x] = __float2half_rn(g.alpha*sum);
}

template<bool QK, bool PTX, int BM, int BN>
void prefill(const GemmBatch& g, cudaStream_t stream) {
    const dim3 grid(g.n / BN, g.m / BM, g.batch_count);
    tensor_gemm<QK, PTX, BM, BN><<<grid, Panels<BM, BN, QK>::threads, 0, stream>>>(g);
}
}  // namespace

void optimized_gemm(const GemmBatch& g, cudaStream_t stream, GemmAlgo algo,
                    float* workspace, size_t workspace_floats) {
    const bool qk = g.transpose_b && g.output_type == CUDA_R_32F;
    const bool pv = !g.transpose_b && g.output_type == CUDA_R_16F;
    if (!g.aligned16 || !g.a || !g.b || !g.c || g.m <= 0 || g.n <= 0 || g.k <= 0 ||
        g.lda < g.k || g.ldb < (qk ? g.k : g.n) || g.ldc < g.n ||
        g.batch_count <= 0 || g.batch_count > 65535 || g.m > 32*65535 ||
        (!qk && !pv) || ((g.lda | g.ldb | g.ldc) % 8 != 0)) {
        baseline_gemm(g, stream);
        return;
    }
    if (g.m == 4 && qk && g.k == 128 && g.n % 64 == 0) {
        decode_qk<<<dim3(g.n/64,1,g.batch_count),128,0,stream>>>(g);
    } else if (g.m == 4 && pv && g.n == 128 && g.k % 128 == 0) {
        constexpr int parts = 8;
        // On SM89 the extra launch pays off for the 4096-token decode.
        const bool split = algo == GemmAlgo::SplitK8 || (algo == GemmAlgo::Auto && g.k >= 4096);
        if (workspace && workspace_floats >= std::size_t(g.batch_count)*parts*4*128 &&
            g.k >= 1024 && split) {
            decode_pv<parts,16><<<dim3(4,parts,g.batch_count),128,0,stream>>>(g, workspace);
            CUDA_CHECK(cudaGetLastError());
            finish_pv<parts><<<4*g.batch_count,128,0,stream>>>(g, workspace);
        } else if (algo == GemmAlgo::BlockReduce) {
            decode_pv<1,32><<<dim3(4,1,g.batch_count),256,0,stream>>>(g, nullptr);
        } else {
            decode_pv<1,32,2><<<dim3(8,1,g.batch_count),256,0,stream>>>(g, nullptr);
        }
    } else if ((g.m | g.n | g.k) % 32 == 0) {
        const bool big = (g.m | g.n) % 64 == 0;
        if (algo == GemmAlgo::Wmma && big) {
            if (qk) prefill<true,false,64,64>(g, stream);
            else prefill<false,false,64,64>(g, stream);
        } else if (big && algo != GemmAlgo::Mma32) {
            if (qk) prefill<true,true,64,64>(g, stream);
            else prefill<false,true,64,64>(g, stream);
        } else {
            if (qk) prefill<true,true,32,32>(g, stream);
            else prefill<false,true,32,32>(g, stream);
        }
    } else {
        baseline_gemm(g, stream);
        return;
    }
    CUDA_CHECK(cudaGetLastError());
}

void custom_gemm(const GemmBatch& g, cudaStream_t stream) {
    optimized_gemm(g, stream, GemmAlgo::Auto);
}
}  // namespace cuops::tf
