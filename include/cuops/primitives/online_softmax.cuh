#pragma once

#include <cuda_runtime.h>
#include <math_constants.h>

namespace cuops::tf::primitives {

// Keep the denominator and the optional PV numerator in the same scale.
// The identity (-inf, 0) also represents an entirely masked prefix.
struct OnlineNormalizer {
    float peak, sum;

    // Return the factor to apply to the previous PV numerator.
    __device__ float advance(float tile_max) {
        const float next = fmaxf(peak, tile_max);
        const float factor = peak == -CUDART_INF_F ? 0.f : expf(peak - next);
        peak = next;
        sum *= factor;
        return factor;
    }

    __device__ float weight(float score) const {
        return peak == -CUDART_INF_F ? 0.f : expf(score - peak);
    }
};

}  // namespace cuops::tf::primitives
