#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>

namespace cuops::tf {

// All GPU tensors use distinct contiguous storage, except the documented
// in-place RoPE/softmax. Inputs should be finite (softmax also accepts -inf).

// Adjacent-pair RoPE on [B,S,H,D] and [B,S,KV,D], D even. Each output can
// alias its corresponding input exactly: a thread owns both halves of a pair.
void rope_out(const half* q, const half* k, half* out_q, half* out_k, int batch, int seq,
              int heads, int kv_heads, int dim, int offset, float theta, cudaStream_t stream);

void rope(half* q, half* k, int batch, int seq, int heads, int kv_heads, int dim,
          int offset, float theta, cudaStream_t stream);

// Rotate Q and write rotated K directly into the KV cache alongside V.
// Q may alias out_q. Cache position and RoPE position both start at offset.
void rope_append_kv(const half* q, const half* k, const half* v, half* out_q,
                    half* cache_k, half* cache_v, int batch, int seq, int capacity,
                    int heads, int kv_heads, int dim, int offset, float theta,
                    cudaStream_t stream);

// Copy [B,S,KV,D] into [B,capacity,KV,D] at positions [offset,offset+S).
void append_kv(const half* k, const half* v, half* cache_k, half* cache_v,
               int batch, int seq, int capacity, int kv_heads, int dim, int offset,
               cudaStream_t stream);

// In-place row softmax. Fully masked (-inf) rows become all zeros.
void softmax(float* x, int count, int cols, cudaStream_t stream);

// Row-wise FP32 transforms. Exact input/output aliasing is supported.
// Both map fully masked rows (-inf) to zero. Block online softmax streams
// fixed-size tiles and rereads the logits once to emit normalized values.
void softmax_out(const float* x, float* out, int count, int cols, cudaStream_t stream);
void block_online_softmax(const float* x, float* out, int count, int cols, cudaStream_t stream);

// Q and out [batch, heads, dim], K/V [batch, capacity, kv_heads, dim].
// One query token attends to [0, kv_len). Zero capacity defaults to kv_len.
// A split owns a contiguous, nonempty range of KV tokens.
// The workspace is caller-owned FP32 storage, reusable on the same stream.
// splits=1 writes output directly, with no scratch. Zero disables the optional
// decoder backend. flash_decode itself requires 1 <= splits <= min(32, kv_len).
struct FlashDecodeWorkspace {
    float* data = nullptr;
    std::size_t floats = 0;
    int splits = 0;
};
// Suggested split count. Callers may override it to tune for other devices.
int flash_decode_splits(int batch, int heads, int kv_heads, int kv_len);
std::size_t flash_decode_workspace_floats(int batch, int heads, int dim, int splits);
void flash_decode(const half* q, const half* k, const half* v, half* out,
                  int batch, int kv_len, int heads, int kv_heads, int dim,
                  FlashDecodeWorkspace workspace, cudaStream_t stream, int capacity = 0);

// Q, output [B,S,H,D], K,V [B,capacity,KV,D]. The first kv_len positions are
// valid. A causal query i sees through key kv_len - seq + i. 1 <= D <= 256.
void attention(const half* q, const half* k, const half* v, half* out,
               int batch, int seq, int kv_len, int heads, int kv_heads, int dim,
               bool causal, cudaStream_t stream, int capacity = 0);

// The caller owns FP32 workspace [B,S,H,kv_len], left containing probabilities.
void attention_unfused(const half* q, const half* k, const half* v, half* out,
                       float* scores, int batch, int seq, int kv_len, int heads,
                       int kv_heads, int dim, bool causal, cudaStream_t stream,
                       int capacity = 0);

}  // namespace cuops::tf
