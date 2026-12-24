# cuOps

以 C++17 和 CUDA 学习 Transformer 推理算子。A800（SM80）、RTX 4060（SM89）和 RTX PRO 6000 Blackwell（SM120）共用一套算子源码，通过 [YAML 配置](#设备与内核配置)选择架构和调优参数。

## PRO 6000 与 RTX 4060 的实验范围

PRO 6000 测了从单个算子到两层 Decoder 的完整流程。4060 Laptop 留存的两批数据集中在 Attention，分别考察 GEMM 实现与融合、长序列解码的 KV 分段。三批实验都用 CUDA Event 计时，每轮预热 10 次，共跑 3 轮。

| 实验与数据 | 主要对照 | 每轮组数 × 每组调用次数 |
|---|---|---:|
| [PRO 6000 · `0eb62f1`](docs/asset/pro6000/three_run_stats.csv) | 7 个程序、252 组配置，覆盖线性层、逐元素算子、Attention、量化、MMA、原生 FP4 和 Decoder 的 CUDA Graph 回放 | 21 × 50 |
| [4060 · GEMM 专项 · `5fe13af`](https://github.com/Asunazzz123/cuOps/blob/5fe13af26a33844cc9191d9f3d68e3158e28a278/docs/asset/attention/timings.csv) | 4 种 Attention 形状，每种 8 条路径，比较分步、Online、原始与分块 GEMM，以及自定义 GEMM 和 cuBLAS 的分步与融合实现 | 15 × 50 |
| [4060 · 解码专项 · `3c5d4db`](https://github.com/Asunazzz123/cuOps/blob/3c5d4dbe463d039936d3c16843e3b22932d97426/docs/asset/attention/flash_decode.csv) | 独立 FP32 Softmax 的 warp 与 block 实现，以及单 token GQA 的单段与跨线程块分段实现 | 11 × 30 |

## Attention 性能对比

在 **RTX PRO 6000 Blackwell Server Edition** 上，单 token Decode 改用 Online 后，KV 长度为 2048 和 4096 的两组都加速 **3.81×**。Prefill 的结果相反，保留中间分数的分步实现更快。RTX 4060 Laptop 的两组 Prefill 则都由 Online 领先。

下表为因果 Attention 延迟（μs），从 FP16 Q、K、V 计到输出，不含投影、RoPE 和 KV 写入。加速比按同一卡的分步耗时除以 Online 耗时计算，低于 1 表示 Online 更慢。场景中的数字为 KV 长度，Prefill 的查询长度与之相同，Decode 每次查询 1 个 token。

| 场景 | B / H / KV / D | PRO 6000 分步 | PRO 6000 Online | 加速比 | 4060 分步 | 4060 Online | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|
| Prefill 128 | 1 / 16 / 4 / 64 | **36.88** | 53.26 | 0.69× | 100.47 | **74.96** | 1.34× |
| Prefill 256 | 1 / 8 / 2 / 128 | **75.81** | 112.66 | 0.67× | 242.77 | **213.36** | 1.14× |
| Decode 2048 | 1 / 32 / 8 / 128 | 463.42 | **121.71** | 3.81× | 395.28 | **114.46** | 3.45× |
| Decode 4096 | 8 / 16 / 4 / 128 | 917.20 | **240.59** | 3.81× | 1469.54 | **484.52** | 3.03× |

每组取单次调用的平均耗时，每轮取组间中位数，再取三轮中位数。[4060 数据](docs/asset/attention/rtx4060.csv) 仅取 GEMM 专项中形状相同的 `materialized` 和 `online`。PRO 6000（SM120，CUDA 13.0）与 4060 Laptop（SM89，CUDA 12.9）的源码版本和采样配置不同，跨卡差异不能单独归因于硬件。

### 4060 额外测了哪些优化

- **Prefill 的 GEMM 与融合**　Prefill 256 中，自定义 GEMM 将掩码、Softmax 和 FP16 转换合并后，完整 Attention 从 75.08 降至 41.35 μs。cuBLAS 同样融合后为 46.12 μs，两者三轮耗时范围有重叠。
- **Decode 的 KV 分段**　两张卡共有的 Online 路径在一个线程块内用 8 个 warp 分摊一行。4060 解码专项的 GQA Flash-Decoding 让多个线程块分别处理 KV 片段，再用独立 kernel 合并。计入合并后，Decode 2048（16 段）从同批 Online 的 88.85 降至 26.58 μs（3.34×），Decode 4096（4 段）从 505.31 降至 381.88 μs（1.32×）。
- **独立 Softmax**　将一行交给整个线程块处理，32 × 2048 和 128 × 4096 两组相对单 warp 分别加速 3.45× 和 6.28×。这两项只计 Softmax。

当前代码已将上述三项优化纳入共享测试。下文的 PRO 6000 数据来自接入前的 `0eb62f1`，未测这三项。4060 的两份专项记录也没有对应的 Decoder 回放或原生 SM120a FP4 数据。

### PRO 6000 上的 kernel 时间线

![四组 Attention 的 Nsight Systems 时间线，每组上行为分步 QK、Softmax、PV，下行为 Online](docs/asset/attention/pipeline.svg)

[分步实现](src/attention/attention.cu) 依次计算 QKᵀ、Softmax 和 PV。Decode 2048 中，单是 PV 就用了 **367.79 μs**。Online 让同一线程块内的 8 个 warp 分段处理 KV，再在共享内存中合并结果，整次调用用了 **120.58 μs**。Prefill 的 Online 每行只用一个 warp，虽然省去了分数矩阵和两次 kernel 发射，两组实测总耗时仍更长。

图中每行从首个 kernel 对齐，保留 kernel 之间的执行间隙。每组共用一个时间比例尺，组间独立缩放。右侧为 [Nsight Systems 三次调用](docs/asset/attention/trace.csv) 中跨度居中的一次。上表采用未开启分析器时的计时。

## PRO 6000 的融合与 CUDA Graph

两层 FP16 Decoder（B=1，H=4，KV=2，D=32，FFN=256，词表大小 512）从 embedding 计到全部 logits，包含 KV 写入，排除采样和建图。单位为 μs。

| 场景 | 拆分 | 融合 | 融合 + Graph 回放 | 回放相对普通融合加速 |
|---|---:|---:|---:|---:|
| Prefill 128 | 167.94 | 180.31 | **136.63** | 1.32× |
| Decode 1（已有 128 个 token） | 163.88 | 106.53 | **57.36** | 1.86× |

Prefill 单独融合后耗时上升，加入 Graph 回放后才快于拆分路径。单 token Decode 在两步中均有收益。这里重复写入同一 KV 位置，不能据此推算连续生成的吞吐量。

- **QKV 与 SwiGLU**　FP16 QKV（M=1，N=6144，K=4096）从三次 GEMM 的 24.63 μs 降至打包投影的 16.48 μs（1.49×）。SwiGLU（128 × 11008）从 12.31 μs 降至 6.17 μs（2.00×）。
- **块缩放 FP4**　M=128、N=K=1024、每 16 个值共享一个 scale。原生 SM120a MMA 耗时 6.15 μs，相比每次解码两侧再调用 cuBLAS（16.38 μs）快 2.66×，与提前解码好的 FP16 cuBLAS（6.24 μs）接近。

[完整计时表](docs/asset/pro6000/three_run_stats.csv) 包含 252 组配置的三轮结果，其中 61 组的轮间极差超过中位数的 5%。详见[测试环境、正确性与复现方法](benchmark/README.md#pro-6000-实测记录)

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

去掉 `--quick` 可跑完整形状。结果保存在 `benchmark/results/<本次目录>/all.csv`，可在[交互学习页](docs/transformer.html)末尾本地打开。仓库内的 [quant_study.csv](benchmark/quant_study.csv) 是 CPU 合成模型的量化误差实验。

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


