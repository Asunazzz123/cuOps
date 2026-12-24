# cuOps

以 C++17 和 CUDA 学习 Transformer 推理算子。A800（SM80）、RTX 4060（SM89）和 RTX PRO 6000 Blackwell（SM120）共用一套算子源码，通过 [YAML 配置](#设备与内核配置)选择架构和调优参数。

## PRO 6000 与 RTX 4060 的实验范围

**RTX PRO 6000 Blackwell Server Edition** 上，自定义融合 GEMM 在两组 Prefill 和 Decode 4096 中耗时最低。Decode 2048 则由 GQA Flash-Decoding 领先，计入最终归约后为 **16.41 μs**，相对同批 Online 加速 **7.58×**。

| 实验与数据 | 主要对照 | 每轮组数 × 每组调用次数 |
|---|---|---:|
| [PRO 6000 · `68cf425`](docs/asset/pro6000/68cf425/three_run_stats.csv) | 7 个程序、416 组配置，覆盖 Attention、Softmax、线性层、逐元素算子、量化、MMA、原生 FP4 和两层 Decoder | 21 × 50 |
| [4060 Laptop · GEMM 专项 · `5fe13af`](docs/asset/attention/timings.csv) | 4 种 Attention 形状，每种 8 条路径，比较 GEMM 实现和中间算子融合 | 15 × 50 |
| [4060 Laptop · 解码专项 · `3c5d4db`](docs/asset/attention/flash_decode.csv) | 独立 FP32 Softmax、单 token GQA 的单段与跨线程块分段实现 | 11 × 30 |

各批均使用 CUDA Event，预热 10 次，每组取单次调用的平均耗时，每轮取组间中位数，再取三轮中位数。下表延迟均为 μs，加速比使用同卡、同批、同形状的数据。PRO 6000（SM120，CUDA 13.0）与 4060 Laptop（SM89，CUDA 12.9）的代码版本和采样配置不同，跨卡差异不能单独归因于硬件。

## Attention 性能对比

### PRO 6000

因果 Attention 从已有的 FP16 Q、K、V 计到输出，包含分段归约，不含投影、RoPE 和 KV 写入。场景数字为 KV 长度，Prefill 的查询长度与之相同，Decode 每次查询 1 个 token。粗体为每行最低延迟，末列为 Online 耗时除以该值。

| 场景 | B / H / KV / D | 分步 | Online | 自定义 GEMM | 自定义融合 | cuBLAS 融合 | GQA Flash | 相对 Online |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Prefill 128 | 1 / 16 / 4 / 64 | 36.89 | 55.28 | 18.45 | **10.88** | 11.90 | — | 5.08× |
| Prefill 256 | 1 / 8 / 2 / 128 | 77.87 | 116.73 | 22.58 | **14.38** | 14.50 | — | 8.12× |
| Decode 2048 | 1 / 32 / 8 / 128 | 474.26 | 124.41 | 26.65 | 20.49 | 17.45 | **16.41** | 7.58× |
| Decode 4096 | 8 / 16 / 4 / 128 | 944.55 | 246.85 | 45.07 | **28.69** | 32.77 | 79.84 | 8.60× |

- **Prefill 256**　8.12× 包含更换计算路径和融合两部分收益。固定自定义 GEMM 后，将掩码、Softmax 和 FP16 转换合并，延迟从 22.58 降至 14.38 μs，单看融合加速 **1.57×**。与 cuBLAS 融合仅差 0.12 μs。
- **单 token Decode**　Online 在同一线程块内用 8 个 warp 分摊 KV。GQA Flash 让多个线程块分别计算 KV 片段，再合并结果。2048 用 16 段，4096 用 4 段。两组的 batch 和头数也不同，不能仅根据长度选择实现。

### RTX 4060 Laptop 对照

同样四种形状下，4060 的两组 Prefill 都是 Online 快于分步，PRO 6000 则相反。两张卡的自定义融合路径在这两组 Prefill 中都快于 Online。

| 4060 GEMM 专项 | [分步](docs/asset/attention/rtx4060.csv) | Online | 自定义 GEMM | 自定义融合 | cuBLAS 融合 |
|---|---:|---:|---:|---:|---:|
| Prefill 128 | 100.47 | 74.96 | 61.12 | 56.59 | 61.11 |
| Prefill 256 | 242.77 | 213.36 | 75.08 | 41.35 | 46.12 |
| Decode 2048 | 395.28 | 114.46 | 50.79 | 43.11 | 49.68 |
| Decode 4096 | 1469.54 | 484.52 | 482.45 | 415.01 | 418.55 |

4060 的解码专项独立计时，以下采用该批自己的 Online 基线。两张卡上，GQA 单段都慢于 Online，跨线程块分段后才取得加速。

| 解码专项 | Online | GQA 单段 | GQA Flash | 相对 Online |
|---|---:|---:|---:|---:|
| PRO 6000 · 2048 | 124.41 | 152.95 | 16.41 | 7.58× |
| 4060 · 2048 | 88.85 | 111.21 | 26.58 | 3.34× |
| PRO 6000 · 4096 | 246.85 | 301.72 | 79.84 | 3.09× |
| 4060 · 4096 | 505.31 | 554.19 | 381.88 | 1.32× |

[4060 延迟图](docs/asset/attention/latency.svg) · [4060 时间线](docs/asset/attention/pipeline.svg) · [逐次发射数据](docs/asset/attention/timeline.csv) · [绘图脚本](benchmark/plot_attention.py)

### PRO 6000 上的 kernel 时间线

![PRO 6000 上四组 Attention 的真实 kernel 时间线，比较自定义 GEMM、两种融合路径和 GQA Flash](docs/asset/pro6000/68cf425/pipeline.svg)

- **看融合**　Prefill 中，Custom 的三个橙色 kernel 合并为 Custom fused 的一个 `masked_softmax_half`，整次调用由 5 次发射减少到 3 次。
- **看归约**　Decode 4096 中，自定义融合路径将 PV 拆为 8 份，末尾的红色短条是 `finish_pv`。GQA Flash 的绿色与深灰色段分别是分段计算和最终合并。

图中每行从首个 kernel 对齐，保留执行间隙。每组独立缩放，组内共用比例尺。右侧标出 [Nsight Systems 三次调用](docs/asset/pro6000/68cf425/trace.csv) 中跨度居中的一次。性能对比以上方未开启分析器的计时为准。

### 独立 FP32 Softmax

[Block Online Softmax](src/attention/online_softmax.cu) 用整个线程块处理一行。下表只计 Softmax，加速比为 Warp 耗时除以 Block Online 耗时。

| 行 × 列 | PRO 6000 Warp | Block Online | 加速比 | 4060 Warp | Block Online | 加速比 |
|---|---:|---:|---:|---:|---:|---:|
| 32 × 2048 | 30.76 | 6.17 | **4.98×** | 30.38 | 8.80 | 3.45× |
| 128 × 4096 | 82.53 | 10.27 | **8.04×** | 89.98 | 14.34 | 6.28× |

## PRO 6000 的融合与 CUDA Graph

两层 FP16 Decoder（B=1，H=4，KV=2，D=32，FFN=256，词表大小 512）从 embedding 计到全部 logits，包含 KV 写入，排除采样和建图。末列比较普通融合在启用 Graph 前后的耗时。

| 场景 | 拆分 | 普通融合 | 普通融合 + Graph | GQA Flash | GQA Flash + Graph | 回放加速 |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 128 | 172.13 | 184.45 | **140.55** | — | — | 1.31× |
| Decode 1（前缀 128） | 172.08 | 106.57 | **59.00** | 123.00 | 77.22 | 1.81× |

短前缀 Decode 中，普通融合的 Graph 回放比 GQA Flash 回放快 18.22 μs。这里重复写入同一 KV 位置，不能据此推算连续生成的吞吐量。

- **QKV 与 SwiGLU**　FP16 QKV（M=1，N=6144，K=4096）从三次 GEMM 的 24.63 μs 降至打包投影的 16.73 μs（1.47×）。SwiGLU（128 × 11008）从 12.29 μs 降至 6.17 μs（1.99×）。
- **块缩放 FP4**　M=128、N=K=1024、每 16 个值共享一个 scale。原生 SM120a MMA 耗时 6.17 μs，相比每次解码两侧再调用 cuBLAS（16.59 μs）快 2.69×，与提前解码好的 FP16 cuBLAS（6.35 μs）接近。

[完整计时表](docs/asset/pro6000/68cf425/three_run_stats.csv) 中有 95/416 项的轮间极差超过中位数的 5%。[测试环境与复现方法](benchmark/README.md#pro-6000-实测记录)中保留了[旧版 252 项结果](docs/asset/pro6000/three_run_stats.csv)和对应时间线。

## 分块 Softmax 与 GQA 解码

- [Block Online Softmax](src/attention/online_softmax.cu) 每个 CTA 处理一行，默认 128 个线程每轮处理 512 列。第一遍按块更新最大值和归一化分母，第二遍写回概率。允许输入输出指针相同，全为负无穷的行输出零。
- [GQA Flash-Decoding](src/attention/flash_decode.cu) 用连续的 KV 分段和 64 个 token 的小块，每个 CTA 为同一 KV 头的最多 4 个查询头计算 QK、在线归一化和 PV。D=128、每组查询头数为 4 的倍数且 Q/K 满足 16 字节对齐时，QK 使用 Tensor Core。其余形状使用 SIMT，支持 D=1…256。各段共享同一套[在线归一化规则](include/cuops/primitives/online_softmax.cuh)。
- 多段时，`gqa_split_kernel` 按查询头写出各段的 FP32 分子向量、最大值和分母。`gqa_merge_kernel` 以所有段的最大值为基准，按 `exp(段最大值 - 全局最大值)` 重缩放各段分子与分母，分别求和后相除。工作区为 `B × H × splits × (D + 2)` 个 float，无需写出整行分数或概率。单段直接输出，工作区为零。

调用者按 [Attention 接口](include/cuops/ops/attention.h) 在计时或 CUDA Graph 捕获前分配工作区。K/V 布局为 `[B, capacity, KV, D]`，读取前 L 个 token。以下示例的 `scratch` 指向至少 `n` 个 float 的独立设备内存，n 为零时可传空指针。

```cpp
namespace tf = cuops::tf;
tf::block_online_softmax(logits, probabilities, rows, cols, stream);
const int splits = tf::flash_decode_splits(B, H, KV, L);
const auto n = tf::flash_decode_workspace_floats(B, H, D, splits);
tf::FlashDecodeWorkspace flash{scratch, n, splits};
tf::flash_decode(q, k, v, out, B, L, H, KV, D, flash, stream, capacity);
```

[Decoder](src/decoder/decoder.cu) 默认保留 Online 路径。单 token 解码时用 `L = offset + 1` 计算分段数，将最后两个参数设为 `nullptr, flash` 即可启用。不同层在同一 stream 上复用工作区。[Decoder 测试](benchmark/decoder.cu) 覆盖直接执行及 CUDA Graph 回放。

### 复现与检查

在仓库根目录构建并执行以下命令。三轮计时分别保存标准输出，测试程序将校验日志写到标准错误。

```sh
cmake --preset rtx4060
cmake --build build/rtx4060 --target bench_attention bench_decoder
ctest --test-dir build/rtx4060 -R 'gpu_(attention|decoder)' --output-on-failure
build/rtx4060/benchmark/bench_attention --warmup 10 --samples 11 --repeats 30
build/rtx4060/benchmark/bench_decoder --check-only
```

在 Nsight Systems 中查找 `attention/gqa_flash` 下的 `timed` 范围。多段解码依次发射 `gqa_split_kernel` 和 `gqa_merge_kernel`，单段对照 `attention/gqa_single` 只发射前者。独立 Softmax 对照使用 `softmax/warp` 和 `softmax/block_online`。

## 本地运行

CPU 对照测试与量化误差实验使用 CMake 3.25+、C++17 和 yaml-cpp 0.8，无需 CUDA 或 Python。缺少 yaml-cpp 时 CMake 会下载源码，离线可指定 `-DFETCHCONTENT_SOURCE_DIR_YAML-CPP=/path/to/yaml-cpp`。

```sh
cmake --preset cpu
cmake --build build/cpu --parallel 4
ctest --test-dir build/cpu --output-on-failure
build/cpu/benchmark/study_quant
```

在装有 CUDA Toolkit 和匹配驱动的 Linux 目标机上，按卡选择一个命令。脚本会构建、运行 CPU 测试并依次执行带数值检查的 CUDA 实验。

```sh
benchmark/run.sh a800 --quick
benchmark/run.sh rtx4060 --quick
benchmark/run.sh pro6000 --quick
```

去掉 `--quick` 可跑完整形状。结果保存在 `benchmark/results/<本次目录>/all.csv`。仓库内的 [quant_study.csv](benchmark/quant_study.csv) 是 CPU 合成模型的量化误差实验。

## 设备与内核配置

单卡预设分别读取 [sm80.yaml](setting/device/sm80.yaml)、[sm89.yaml](setting/device/sm89.yaml) 和 [sm120.yaml](setting/device/sm120.yaml)。设备文件里的同名参数优先于 [kernels.yaml](setting/kernels.yaml)。例如只调 PRO 6000 时，可在 `sm120.yaml` 中添加以下两行，再运行 `benchmark/run.sh pro6000` 重新构建。示例值仅供测试。

```yaml
softmax_threads: 256
flash_decode_target_ctas: 256
```

| 编译期参数 | 默认值 | 作用 |
|---|---:|---|
| `gemm_prefill_tile` | 64 | 自定义 Attention GEMM 自动选择 32 或 64 边长的方块，受形状和对齐限制 |
| `gemm_pv_split_min_length` | 4096 | Decode PV 自动启用 Split-K8 的长度阈值，最小 1024，需满足形状和工作区要求 |
| `softmax_threads` / `softmax_items` | 128 / 4 | 独立 Block Online Softmax 的线程数和每线程处理元素数。线程数为 32 的倍数且不超过 1024，每线程可选 1、2、4、8 |
| `flash_decode_splits` / `flash_decode_target_ctas` | 0 / 128 | 0 表示按目标线程块数自动分段。设为 1–32 可固定分段数，最多取 KV 长度 |

[runtime.yaml](setting/runtime.yaml) 控制输入形状、模型参数和计时次数，修改后下次启动生效。用 `--config FILE` 可临时覆盖部分运行参数。切换旧构建目录时，如缓存仍指向 `setting/conv` 或旧架构，先运行 `cmake --fresh --preset pro6000`。原生 FP4 仍由 SM120a 独立目标构建。

## 代码地图

对外接口放在 [include/cuops/ops/](include/cuops/ops/)。例如调用解码器时，包含 `cuops/ops/decoder.h`，在 CMake 中链接 `cuops_transformer`。旧的 `cuops/decoder.cuh` 等整算子头文件已移除。函数名、参数和默认值保持原样。

- [src/](src/) 按算子组织具体 kernel、启动函数与模板实例化。[linear.cu](src/gemm/linear.cu) 显式实例化 FP16、BF16 和 FP32，修改 WMMA 内核时只需重新编译对应的实现文件并重新链接。
- [primitives/](include/cuops/primitives/) 保存可内联的归约、异步复制与编解码模板。[arch/](include/cuops/arch/) 封装依赖指令集的 PTX。仅由使用它们的实现文件包含。
- [src/CMakeLists.txt](src/CMakeLists.txt) 构建通用静态库。SM120a 专用接口为 `cuops/ops/fp4_sm120a.h`，单独链接 `cuops_fp4_sm120a`。同一 kernel 与其启动函数在同一编译单元内，无需启用跨文件设备链接。

| 实现 | 主要内容 |
|---|---|
| [model.hpp](include/cuops/model.hpp) · [decoder.cu](src/decoder/decoder.cu) | 多层 pre-norm 因果解码器，分段 prefill、逐 token decode、FP16 和混合权重格式 |
| [pointwise.cu](src/pointwise/pointwise.cu) · [norm.cu](src/pointwise/norm.cu) | Embedding、Add、RMSNorm、LayerNorm、SiLU、SwiGLU、greedy |
| [linear.cu](src/gemm/linear.cu) · [wmma.cu](src/gemm/wmma.cu) | cuBLAS FP32/BF16/FP16，手写 FP16 WMMA、异步双缓冲、Bias + GELU |
| [attention.cu](src/attention/attention.cu) · [rope_kv.cu](src/attention/rope_kv.cu) | 相邻配对 RoPE、KV 缓存、softmax、MHA/GQA/MQA、在线注意力、长历史分段归约 |
| [optimized.cu](src/gemm/optimized.cu) · [attention_gemm.cuh](benchmark/attention_gemm.cuh) | Attention 专项的自定义 GEMM、cuBLAS 和掩码 + Softmax + FP16 转换融合。Decoder 的稠密投影仍走 cuBLAS |
| [online_softmax.cu](src/attention/online_softmax.cu) · [flash_decode.cu](src/attention/flash_decode.cu) | 独立 Block Online Softmax、支持跨线程块分段归约的 GQA Flash-Decoding。Decoder 单步可传入 `FlashDecodeWorkspace` 启用 |
| [quant.cu](src/quant/quant.cu) | 逐行分组 INT8/INT4/E4M3/E2M1，融合解码点积、W8A8 DP4A |
| [mma.cu](src/gemm/mma.cu) · [fp4_sm120a.cu](src/quant/fp4_sm120a.cu) | 显式 warp 级 INT8、FP8 MMA 和 SM120a 原生块缩放 FP4 |
| [benchmark/](benchmark/) · [tests/](tests/) | 可选 CUTLASS 基线、CUDA Graph、分离与融合对照、CPU 参考和边界测试 |


