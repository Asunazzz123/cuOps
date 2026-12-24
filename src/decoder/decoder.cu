#include "cuops/ops/decoder.h"
#include "cuops/ops/attention.h"
#include "cuops/ops/linear.h"
#include "cuops/ops/pointwise.h"
#include "cuops/ops/quant.h"

namespace cuops::tf {

void Projection::operator()(cublasHandle_t handle, const half* in, half* out,
                            int m, int n, int k, cudaStream_t stream) const {
    if (weight) linear(handle, in, weight, out, m, n, k, stream);
    else quant_linear(in, codes, scales, out, m, n, k, group, format, stream);
}

// ids [B,S], logits [B,S,V]. Allocate cache [depth,2,B,capacity,KV,D] once.
// The caller initializes the prefix [0,offset) by previous calls and advances
// offset only after appending this chunk. No allocation, transfer or sync here.
// Non-null scores [B,S,H,offset+S] selects the unfused comparison path.
void decoder(const Config& c, const DeviceModel& model, cublasHandle_t handle,
             const int* ids, int seq, int offset, half* cache, half* workspace,
             half* logits, cudaStream_t stream, float* scores, FlashDecodeWorkspace flash) {
    c.validate(seq, offset);
    if (flash.splits) {
        const auto need = flash_decode_workspace_floats(c.batch, c.heads, c.dim, flash.splits);
        if (seq != 1 || scores || flash.splits > offset+1 ||
            (need && (!flash.data || flash.floats < need)))
            throw std::invalid_argument("invalid decoder flash workspace or sequence");
    }
    if (!cache || !workspace || !logits || model.layers.size() != std::size_t(c.depth))
        throw std::invalid_argument("invalid decoder buffers or layer count");
    const int m = c.batch * seq, h = c.hidden(), kv = c.kv();
    const auto nh = std::size_t(m) * h, nk = std::size_t(m) * kv, nf = std::size_t(m) * c.ffn;
    const auto stride = std::size_t(c.batch) * c.capacity * kv;
    half* x = workspace;
    half* norm = x + nh;
    half* q = norm + nh;
    half* attn = q + nh;
    half* k = attn + nh;
    half* v = k + nk;
    half* gate = v + nk;
    half* up = gate + nf;

    embedding(ids, model.embedding, x, m, h, c.vocab, stream);
    rms_norm(x, model.layers.front().attn_norm, norm, m, h, c.epsilon, stream);
    // Fuse each residual with the following normalization, including at the
    // layer boundary. q is dead after attention, so reuse it for both deltas.
    auto residual = [&](const half* gamma) {
        if (scores) {
            add(x, q, x, nh, stream);
            rms_norm(x, gamma, norm, m, h, c.epsilon, stream);
        } else {
            add_rms_norm(x, q, gamma, x, norm, m, h, c.epsilon, stream);
        }
    };
    for (int i = 0; i < c.depth; ++i) {
        const auto& w = model.layers[i];
        half* ck = cache + std::size_t(i) * 2 * stride;
        half* cv = ck + stride;
        w.q(handle, norm, q, m, h, h, stream);
        w.k(handle, norm, k, m, kv, h, stream);
        w.v(handle, norm, v, m, kv, h, stream);
        if (scores) {
            rope(q, k, c.batch, seq, c.heads, c.kv_heads, c.dim, offset, c.theta, stream);
            append_kv(k, v, ck, cv, c.batch, seq, c.capacity, c.kv_heads, c.dim, offset, stream);
            attention_unfused(q, ck, cv, attn, scores, c.batch, seq, offset + seq,
                               c.heads, c.kv_heads, c.dim, true, stream, c.capacity);
        } else {
            rope_append_kv(q, k, v, q, ck, cv, c.batch, seq, c.capacity, c.heads,
                           c.kv_heads, c.dim, offset, c.theta, stream);
            if (flash.splits)
                flash_decode(q, ck, cv, attn, c.batch, offset + 1, c.heads, c.kv_heads,
                             c.dim, flash, stream, c.capacity);
            else
                attention(q, ck, cv, attn, c.batch, seq, offset + seq, c.heads,
                          c.kv_heads, c.dim, true, stream, c.capacity);
        }
        w.o(handle, attn, q, m, h, h, stream);
        residual(w.ffn_norm);
        w.gate(handle, norm, gate, m, c.ffn, h, stream);
        w.up(handle, norm, up, m, c.ffn, h, stream);
        if (scores) {
            silu(gate, gate, nf, stream);
            multiply(gate, up, gate, nf, stream);
        } else {
            swiglu(gate, up, gate, nf, stream);
        }
        w.down(handle, gate, q, m, h, c.ffn, stream);
        residual(i + 1 < c.depth ? model.layers[i + 1].attn_norm : model.final_norm);
    }
    model.lm_head(handle, norm, logits, m, c.vocab, h, stream);
}
}  // namespace cuops::tf
