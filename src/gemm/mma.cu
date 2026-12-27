#include "cuops/kernels.hpp"
#include "cuops/ops/mma.h"
#include "cuops/arch/mma.cuh"
#include "cuda_check.cuh"
#include "cuops/mma_layout.hpp"

#include <cuda_fp16.h>
#include <type_traits>

namespace cuops::tf {
namespace mma_detail {

using Byte = std::uint8_t;
constexpr int warps = kernels::mma_warps;

template<bool Aligned>
__device__ __forceinline__ unsigned load_word(const Byte* data, int rows, int k, int row, int col) {
    if constexpr (Aligned) {
        const auto* ptr = data + std::size_t(row) * k + col;
        return *reinterpret_cast<const unsigned*>(ptr);
    } else {
        return mma_layout::pack4(data, rows, k, row, col);
    }
}

// One warp computes a 16x8 tile. Keep the raw register mapping visible:
// four A registers and two B registers per lane, four accumulator values.
// Supported by both SM80 and SM120 for INT8; FP8 requires SM89 or newer.
template<Quant Fmt, bool Aligned = false>
__global__ void project(const Byte* x, const float* xs, const Byte* w, const float* ws,
                        half* y, int m, int n, int k, std::size_t tiles, int tiles_n) {
    constexpr bool fp8 = Fmt == Quant::FP8;
    const int lane = threadIdx.x % 32;
    for (std::size_t tile = blockIdx.x * warps + threadIdx.x / 32; tile < tiles;
         tile += gridDim.x * warps) {
        const int row = int(tile / tiles_n) * 16, col = int(tile % tiles_n) * 8;
        std::conditional_t<fp8, float, int> acc[4] = {};
        const int panels = (k - 1) / 32 + 1;
        for (int p = 0; p < panels; ++p) {
            unsigned a[4], b[2];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const auto pos = mma_layout::a(lane, 4 * i);
                a[i] = load_word<Aligned>(x, m, k, row + pos.row, p * 32 + pos.col);
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const auto pos = mma_layout::b(lane, 4 * i);
                b[i] = load_word<Aligned>(w, n, k, col + pos.col, p * 32 + pos.row);
            }
            // All 32 lanes participate, including lanes holding only padding.
            arch::mma_16x8x32<fp8>(a, b, acc);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto pos = mma_layout::c(lane, i);
            const int r = row + pos.row, c = col + pos.col;
            if (r < m && c < n)
                y[std::size_t(r) * n + c] = __float2half_rn(float(acc[i]) * xs[r] * ws[c]);
        }
    }
}

template<Quant Fmt>
inline bool supported() {
    constexpr int required = Fmt == Quant::FP8 ? 89 : 80;
    if (Fmt == Quant::FP8 && CUDART_VERSION < 12040) return false;
    cudaFuncAttributes attr{};
    const auto status = cudaFuncGetAttributes(&attr, project<Fmt>);
    if (status == cudaErrorInvalidDeviceFunction || status == cudaErrorNoKernelImageForDevice) {
        cudaGetLastError();
        return false;
    }
    CUDA_CHECK(status);
    // The virtual architecture used for __CUDA_ARCH__ must also qualify.
    // JIT-compiling compute_80 PTX for SM120 cannot add the missing FP8 branch.
    return attr.ptxVersion >= required && attr.binaryVersion >= required;
}

}  // namespace mma_detail

bool mma_supported(Quant fmt) {
    if (fmt == Quant::Int8) return mma_detail::supported<Quant::Int8>();
    if (fmt == Quant::FP8) return mma_detail::supported<Quant::FP8>();
    return false;
}

// Prequantized X[M,K] and W[N,K], one FP32 scale per row (group = K).
// Accumulate INT8 in INT32, or E4M3 in FP32. Scale once and store FP16.
void mma_linear(const std::uint8_t* x, const float* xs, const std::uint8_t* w,
                const float* ws, half* y, int m, int n, int k,
                Quant fmt, cudaStream_t stream) {
    mma_layout::validate(x, xs, w, ws, y, m, n, k, fmt);
    if (!mma_supported(fmt)) throw std::runtime_error("MMA unavailable in selected GPU image");
    const int tiles_n = 1 + (n - 1) / 8;
    const auto tiles = std::size_t(1 + (m - 1) / 16) * tiles_n;
    constexpr int warps = mma_detail::warps;
    const int blocks = int(std::min<std::size_t>(65535, (tiles + warps - 1) / warps));
    if (fmt == Quant::FP8 && mma_layout::can_load_words(x, w, m, n, k))
        mma_detail::project<Quant::FP8, true><<<blocks, 32 * warps, 0, stream>>>(
                x, xs, w, ws, y, m, n, k, tiles, tiles_n);
    else if (fmt == Quant::FP8)
        mma_detail::project<Quant::FP8, false><<<blocks, 32 * warps, 0, stream>>>(
                x, xs, w, ws, y, m, n, k, tiles, tiles_n);
    else
        mma_detail::project<Quant::Int8><<<blocks, 32 * warps, 0, stream>>>(
                x, xs, w, ws, y, m, n, k, tiles, tiles_n);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuops::tf
