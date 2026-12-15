#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include "cuops/model.hpp"
#include "cuops/quant_format.hpp"

namespace cuops::tf {

// Non-owning FP16 or prepacked matrix. A model can mix projection formats.
struct Projection {
    const half* weight = nullptr;
    const std::uint8_t* codes = nullptr;
    const float* scales = nullptr;
    int group = 0;
    Quant format = Quant::Int8;

    void operator()(cublasHandle_t handle, const half* in, half* out,
                    int m, int n, int k, cudaStream_t stream) const;
};
using DeviceModel = Model<const half*, Projection>;

// ids [B,S], logits [B,S,V]. Allocate cache [depth,2,B,capacity,KV,D] once.
// The caller initializes the prefix [0,offset) by previous calls and advances
// offset only after appending this chunk. No allocation, transfer or sync here.
// Non-null scores [B,S,H,offset+S] selects the unfused comparison path.
void decoder(const Config& c, const DeviceModel& model, cublasHandle_t handle,
             const int* ids, int seq, int offset, half* cache, half* workspace,
             half* logits, cudaStream_t stream, float* scores = nullptr);

}  // namespace cuops::tf
