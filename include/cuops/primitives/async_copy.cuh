#pragma once

#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <cstddef>

namespace cuops::tf::linear_detail {

constexpr int tile = 64, depth = 32, threads = 128;
constexpr int pitch = depth + 8;  // skew rows by four shared-memory banks

// A 64x32 panel per operand. Fast path requires 16-byte aligned rows, making
// each 8-element chunk either fully valid or fully padded. Otherwise support
// arbitrary strides and K tails with ordinary scalar copies.
template<bool Async>
__device__ __forceinline__ void stage_panel(half* dst, const half* src, int rows, int k,
                                            int row0, int k0) {
    constexpr int width = Async ? 8 : 1;
    #pragma unroll
    for (int i = 0; i < tile * depth; i += threads * width) {
        const int elem = i + threadIdx.x * width;
        const int r = elem / depth, c = elem % depth;
        const int row = row0 + r, col = k0 + c;
        const bool valid = row < rows && col < k;
        half* out = dst + r * pitch + c;
        const half* in = valid ? src + std::size_t(row) * k + col : src;
        if constexpr (Async) {
            __pipeline_memcpy_async(out, in, 16, valid ? 0 : 16);
        } else {
            *out = valid ? *in : __float2half(0.f);
        }
    }
}

}  // namespace cuops::tf::linear_detail
