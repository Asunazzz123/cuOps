#pragma once

#include "cuda_check.cuh"
#include "cuops/fp4_layout.hpp"

#include <cuda_fp4.h>

#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM120_ALL)
#error "Compile the native FP4 experiment separately using -arch=sm_120a"
#endif

namespace cuops::tf::fp4 {

struct View {
    const Word* data;
    const Word* scales;
};

namespace detail {
constexpr int warps = 4;

// One warp per M16 N8 tile. All lanes execute every MMA. Each K64 step reads
// 4 X registers, 2 W registers and one scale register per operand and lane.
// In the .scale_vec::4X form, byte-id must be 0 (all four bytes are used).
static __global__ void mma_kernel(View x, View w, float* y, std::size_t tiles, int n, int k) {
    const Lane lane{int(threadIdx.x % 32)};
    for (std::size_t tile = blockIdx.x * warps + threadIdx.x / 32; tile < tiles;
         tile += gridDim.x * warps) {
        const std::size_t row = (tile / (n / 8)) * 16;
        const std::size_t col = (tile % (n / 8)) * 8;
        float d[4] = {};
        for (int step = 0; step < k / 64; ++step) {
            Word a[4], b[2];
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                a[r] = x.data[(row + lane.x_row(r)) * (k / 8) + 8 * step + lane.x_word(r)];
            #pragma unroll
            for (int r = 0; r < 2; ++r)
                b[r] = w.data[(col + lane.w_row()) * (k / 8) + 8 * step + lane.w_word(r)];
            const Word sa = x.scales[(row + lane.x_scale_row()) * (k / 64) + step];
            const Word sb = w.scales[(col + lane.w_scale_row()) * (k / 64) + step];
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X."
                "f32.e2m1.e2m1.f32.ue4m3 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                "%10, {0,0}, %11, {0,0};\n"
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                  "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            y[(row + lane.y_row(r)) * n + col + lane.y_col(r)] = d[r];
    }
}

// Materialization baseline. One thread decodes a 32-bit payload word.
// UE4M3 * E2M1 products fit exactly in binary16.
static __global__ void decode_kernel(View a, half* output, std::size_t words) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words;
         i += blockDim.x * gridDim.x) {
        const Word data = a.data[i];
        const auto code = static_cast<std::uint8_t>(a.scales[i / 8] >> (8 * ((i / 2) % 4)));
        const half s = static_cast<half>(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3));
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const auto pair = static_cast<std::uint8_t>(data >> (8 * p));
            const half2 q = static_cast<half2>(__nv_cvt_fp4x2_to_halfraw2(pair, __NV_E2M1));
            const half2 value = __hmul2(q, __half2half2(s));
            output[8 * i + 2 * p] = __low2half(value);
            output[8 * i + 2 * p + 1] = __high2half(value);
        }
    }
}

}  // namespace detail

inline void linear(View x, View w, float* y, int m, int n, int k, cudaStream_t stream) {
    validate(m, n, k);
    if (!x.data || !x.scales || !w.data || !w.scales || !y)
        throw std::invalid_argument("null FP4 MMA buffer");
    const std::size_t tiles = std::size_t(m / 16) * (n / 8);
    const auto blocks = std::min<std::size_t>(65535, 1 + (tiles - 1) / detail::warps);
    detail::mma_kernel<<<unsigned(blocks), detail::warps * 32, 0, stream>>>(x, w, y, tiles, n, k);
    CUDA_CHECK(cudaGetLastError());
}

inline void decode(View a, half* output, int rows, int k, cudaStream_t stream) {
    if (!a.data || !a.scales || !output || rows <= 0 || k <= 0 || k % 64)
        throw std::invalid_argument("invalid FP4 decode request");
    const std::size_t words = std::size_t(rows) * (k / 8);
    const auto blocks = std::min<std::size_t>(65535, 1 + (words - 1) / 128);
    detail::decode_kernel<<<unsigned(blocks), 128, 0, stream>>>(a, output, words);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuops::tf::fp4
