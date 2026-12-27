#include "bench.cuh"
#include "attention_gemm.cuh"
#include "cuops/ops/attention.h"
#include "cuops/attention_ref.hpp"

namespace tf = cuops::tf;
namespace bench = cuops::bench;
using bench::Buffer;

static void compare(bench::Suite& b, int batch, int seq, int len, int h, int kv, int dim,
                    bool causal = true, int padding = 0) {
    const int capacity = len + padding;
    const auto rows = std::size_t(batch) * seq * h;
    const auto nq = rows * dim, nkv = std::size_t(batch) * capacity * kv * dim;
    const auto host_q = bench::to_half(bench::random_floats(nq, 11));
    const auto host_k = bench::to_half(bench::random_floats(nkv, 12));
    const auto host_v = bench::to_half(bench::random_floats(nkv, 13));
    std::vector<float> expected(nq);
    tf::ref::attention(bench::to_float(host_q).data(), bench::to_float(host_k).data(),
                       bench::to_float(host_v).data(), expected.data(),
                       batch, seq, len, h, kv, dim, causal, capacity);

    Buffer<half> q(nq), k(nkv), v(nkv), separate(nq), fused(nq), baseline(nq);
    Buffer<float> scores(rows * len);
    q.upload(host_q, b.stream);
    k.upload(host_k, b.stream);
    v.upload(host_v, b.stream);
    auto materialized = [&] {
        tf::attention_unfused(q.data(), k.data(), v.data(), separate.data(), scores.data(),
                              batch, seq, len, h, kv, dim, causal, b.stream, capacity);
    };
    auto online = [&] {
        tf::attention(q.data(), k.data(), v.data(), fused.data(), batch, seq, len, h, kv, dim,
                      causal, b.stream, capacity);
    };
    const int splits = seq == 1 ? tf::flash_decode_splits(batch, h, kv, len) : 1;
    Buffer<float> scratch(tf::flash_decode_workspace_floats(batch, h, dim, 32));
    auto flash = [&](int parts) {
        tf::flash_decode(q.data(), k.data(), v.data(), fused.data(), batch, len, h, kv, dim,
                         {scratch.data(), scratch.size(), parts}, b.stream, capacity);
    };
    const std::string shape = "B=" + std::to_string(batch) + " S=" + std::to_string(seq) +
        " L=" + std::to_string(len) + " H=" + std::to_string(h) + " KV=" + std::to_string(kv) +
        " D=" + std::to_string(dim) + " capacity=" + std::to_string(capacity) +
        " causal=" + std::to_string(causal);
    bench::GemmAttention gemm(b, q.data(), k.data(), v.data(), baseline.data(), scores.data(),
                              batch, seq, len, h, kv, dim, causal, capacity);

    auto test = [&](std::string name, auto fn) {
        CUDA_CHECK(cudaMemsetAsync(fused.data(),0xff,nq*sizeof(half),b.stream));
        CUDA_CHECK(cudaMemsetAsync(baseline.data(),0xff,nq*sizeof(half),b.stream));
        CUDA_CHECK(cudaMemsetAsync(scratch.data(),0xff,scratch.size()*sizeof(float),b.stream));
        fn();
        const bool custom = name=="custom_fused";
        bench::check(name+" "+shape,(custom?baseline:fused).download(b.stream),expected,6e-4f,1e-3f);
        b.measure("attention",name,shape,fn);
    };
    fprintf(stderr,"DEFAULT %d %s\n",splits,shape.c_str());
    test("online",online);
    if(len==2048 || len==4096)
        test("custom_fused",[&]{gemm.run(bench::GemmBackend::Custom,true);});
    int run=std::getenv("ROUND") ? std::atoi(std::getenv("ROUND")) : 1;
    for(int i=0;i<32;++i){
        int n=1+(run==1?i:run==2?31-i:(13*i+7)%32);
        test("split_"+std::to_string(n),[&]{flash(n);});
    }
}
int main(int argc,char** argv){
  return bench::run(argc,argv,[](bench::Suite& b,const cuops::Cases& inputs){
    if(&inputs!=&b.config.quick)return;
    fprintf(stderr,"SM_COUNT %d\n",b.device.multiProcessorCount);
    for(int h:{32,16})for(int batch:{1,2,4,8})for(int len:{512,1024,2048,4096})
        compare(b,batch,1,len,h,h/4,128);
  });
}
