#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM120_ALL)
#error "Compile the native FP4 experiment separately using -arch=sm_120a"
#endif

namespace cuops::tf::arch {

__device__ __forceinline__ void mma_fp4_16x8x64(const std::uint32_t (&a)[4], const std::uint32_t (&b)[2],
                                               std::uint32_t sa, std::uint32_t sb, float (&d)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {0,0}, %11, {0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
}

}  // namespace cuops::tf::arch
