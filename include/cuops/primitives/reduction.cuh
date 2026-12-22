#pragma once

#include <cuda_runtime.h>
#include <math_constants.h>

namespace cuops::tf::primitives {

// All lanes must participate. The result is broadcast to every lane.
template<bool Max>
__device__ inline float warp_reduce(float x) {
    #pragma unroll  // 编译器循环展开
    for (int delta = 16; delta; delta /= 2) {
        const float other = __shfl_xor_sync(0xffffffffu, x, delta);
        x = Max ? fmaxf(x, other) : x + other;
    }
    return x;
}

// Launch exactly Threads threads in a one-dimensional CTA.
template<int Threads, bool Max>
__device__ inline float block_reduce(float x) {
    static_assert(Threads > 0 && Threads <= 1024 && Threads % 32 == 0); // Threads 数小于1024 且能 32为单位线程束分组
    __shared__ float partial[Threads / 32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    x = warp_reduce<Max>(x);
    if (lane == 0) partial[warp] = x;
    __syncthreads(); // 同步
    x = lane < Threads / 32 ? partial[lane] : (Max ? -CUDART_INF_F : 0.f);
    // All warps consume the same partials. Finish reading before reuse.
    __syncthreads();
    return warp_reduce<Max>(x);
}

}  // namespace cuops::tf::primitives
