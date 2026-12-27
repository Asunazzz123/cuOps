# cuOps

用 C++17 和 CUDA 实现 Transformer 推理算子，从单个矩阵乘法测到两层因果 Decoder。A800（SM80）、RTX 4060（SM89）和 RTX PRO 6000（SM120）共用算子源码，设备差异通过 YAML 和编译目标配置。

[快速运行](#本地运行) · [实验复现](benchmark/README.md) · [数据索引](benchmark/README.md#数据索引) · [代码地图](#代码地图)

## 实验导航

| 实验 | 研究问题 | PRO 6000 上的观察 |
|---|---|---|
| [GEMM 与矩阵形状](#gemm-与矩阵形状) | 计算量相同，矩阵形状如何影响延迟？ | 固定 M 和 N×K，异步 WMMA 最慢耗时为最快的 3.24 倍 |
| [量化与低精度 MMA](#量化与低精度-mma) | 压缩权重、减少解码与加速乘法各有什么收益？ | FP8 对齐读取实验加速 4.00×，仍慢于预解码 cuBLAS |
| [Attention 性能对比](#attention-性能对比) | 不同阶段适合哪条计算路径？ | 默认配置下，两组 Prefill 都由自定义融合 GEMM 领先 |
| [GQA 分段搜索](#gqa-分段搜索) | 长历史解码应分成多少段？ | B=8、L=4096 时，4 段改为 32 段，79.89 → 22.37 μs |
| [算子融合](#算子融合) | 减少 kernel 发射能省多少时间？ | SwiGLU 加速 1.99×，同形状的 Add + RMSNorm 耗时接近 |
| [Decoder 与 CUDA Graph](#decoder-与-cuda-graph) | 单算子收益能否延伸到整个 Decoder？ | 前缀 128 的单步解码中，普通融合 + Graph 最快，耗时 59.00 μs |

下文延迟单位均为 **μs**。默认配置取自 [PRO 6000 全套测试](docs/asset/pro6000/68cf425/three_run_stats.csv)（`68cf425`），GEMM 与 GQA 参数扫描来自 `19a6489`。除单独注明的复测外，表中使用三轮 CUDA Event 计时中位数的中位数。跨卡数据来自不同版本与采样配置，速度比只在同卡、同形状的指定基线下计算。

## GEMM 与矩阵形状

在 `19a6489` 上测试线性投影 X[M,K] × W[N,K]ᵀ。固定 N=K=1024 时，**异步 WMMA 比标量加载版快，但 6 组 M 上仍由 FP16 cuBLAS 领先**。右图的 FP8 aligned 是当时单独编译的实验版。当前 [mma_linear](src/gemm/mma.cu) 已按输入形状和地址自动选择读取路径，图表保留原实验数据。

![左图比较 FP16 GEMM，右图比较通用 FP8、对齐读取 FP8 和原生 FP4。横轴为 M，纵轴为微秒](docs/asset/pro6000/19a6489/gemm.svg)

### 相同计算量下改变 N 和 K

固定 M=128，以下三组的 2MNK 都约为 10.74 亿次浮点运算。N 由 4096 降至 1024、K 由 1024 增至 4096 时，输出元素数减少到四分之一，每个点积的长度增加到四倍。异步 WMMA 耗时增加到 3.24 倍，FP16 cuBLAS 增加到 1.44 倍。

| N × K | FP16 cuBLAS | FP16 异步 WMMA | FP4 MMA | FP8 MMA | FP8 对齐实验 |
|---|---:|---:|---:|---:|---:|
| 4096 × 1024 | 8.61 | 16.43 | 14.34 | 71.26 | 20.50 |
| 2048 × 2048 | 12.38 | 28.68 | 14.43 | 77.86 | 20.48 |
| 1024 × 4096 | 12.38 | 53.29 | 18.47 | 124.94 | 24.62 |

固定 M=128、N=K=1024 时，FP16 cuBLAS 用时 **6.24**，标量加载 WMMA 为 30.82，异步双缓冲 WMMA 为 16.39。异步加载相对标量版加速 1.88×。这里比较的是线性投影，Attention 中的 QKᵀ 和 PV 另有专用实现。

[GEMM 三轮数据与有效吞吐量](docs/asset/pro6000/19a6489/gemm.csv) · [复现实验](benchmark/README.md#gemm-与矩阵形状)

## 量化与低精度 MMA

### 权重压缩与推理延迟

在 [CPU 合成模型](benchmark/quant_study.csv) 上，G=32 的 INT4 将投影与 LM head 权重压缩到 FP16 的 31.25%，logits 相对 L2 误差为 7.67%，129 个位置中有 21 个改变了 top-1。这个实验衡量存储和输出误差，实际延迟需要单独测量。

在 [GPU 权重投影测试](docs/asset/pro6000/68cf425/three_run_stats.csv) 中，M=1、N=K=1024、G=32 时，FP16 cuBLAS 为 **4.71**，W4A16 融合解码点积为 10.24，先还原权重再调用 cuBLAS 为 10.30。该形状下，压缩权重没有降低单次投影延迟。

### 原生 MMA 与解码开销

固定 M=128、N=K=1024、每个线程块 4 个 warp。两侧输入均已量化，计时不含量化与传输。每行使用相同量化输入，对照提前解码到 FP16 后调用 cuBLAS，以及每次调用都解码两侧再做 GEMM。表中单位为 μs。

| 输入与输出 | 预解码 + cuBLAS | 每次解码 + cuBLAS | 原生 MMA | 相对每次解码 |
|---|---:|---:|---:|---:|
| FP4 E2M1 → FP32 | 6.24 | 16.47 | **6.15** | 2.68× |
| FP8 E4M3 → FP16，通用 | **6.28** | 14.52 | 32.84 | 0.44× |
| FP8 E4M3 → FP16，对齐实验 | **6.25** | 14.55 | 8.24 | 1.77× |

- **FP4**　[SM120a 块缩放 MMA](src/quant/fp4_sm120a.cu) 每 16 个元素共享一个缩放值。M=128 时与预解码 cuBLAS 接近。M=512 时原生路径为 14.34 μs，慢于预解码的 10.31 μs，仍快于每次解码的 22.84 μs。
- **FP8**　[通用 MMA](src/gemm/mma.cu) 每行使用一个 FP32 缩放值，[pack4](include/cuops/mma_layout.hpp) 逐字节检查边界并组装寄存器。[对齐读取路径](src/gemm/mma.cu) 要求 M、N、K 分别为 16、8、32 的倍数，输入地址按 4 字节对齐，每次直接读取一个 32 位字。相对默认测试的 32.94 μs，实验版降到 8.24 μs（**4.00×**）。表中通用 FP8 的 32.84 μs 来自另加预解码对照的 warp 扫描轮次。
- **比较范围**　FP4 和 FP8 的输入分布、缩放方式和输出精度不同。各自与同一行的 cuBLAS 对照比较，不能由两行的时间比推断硬件峰值。

<details>
<summary>展开每个线程块的 warp 数扫描</summary>

![每个线程块 1、2、4、8、16 个 warp 时，FP4 和 FP8 在不同 M 下的延迟](docs/asset/pro6000/19a6489/warps.svg)

每个 warp 计算 16 × 8 的输出块。增大 `mma_warps` 会把更多 warp 放进同一线程块，同时减少线程块数量。固定 N=K=1024，FP4 在 M=16 时用 4 个 warp 耗时 4.14 μs，增至 16 个后为 10.25 μs。M=512 时则是 8 个 warp 最快（13.26 μs）。通用 FP8 在 M=128 时从 4 个改为 1 个仅从 32.84 降至 32.80 μs，改善远小于对齐读取实验。保留默认值 4。

</details>

[权重量化、INT8 与 FP4/FP8 复现](benchmark/README.md#量化与低精度-mma)

## Attention 性能对比

### PRO 6000 默认配置

B 是批量，H 和 KV 分别为查询头数和 KV 头数，D 是每头维度。分步路径写出分数矩阵，Online 逐步累积归一化结果。自定义融合与 cuBLAS 融合都将掩码、Softmax 和 FP16 转换合为一次发射。

因果 Attention 从已有的 FP16 Q、K、V 计到输出，包含分段归约，不含投影、RoPE 和 KV 写入。场景数字为 KV 长度，Prefill 的查询长度与之相同，Decode 每次查询 1 个 token。粗体为每行最低延迟，末列为 Online 耗时除以该值。

| 场景 | B / H / KV / D | 分步 | Online | 自定义 GEMM | 自定义融合 | cuBLAS 融合 | GQA Flash | 相对 Online |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Prefill 128 | 1 / 16 / 4 / 64 | 36.89 | 55.28 | 18.45 | **10.88** | 11.90 | — | 5.08× |
| Prefill 256 | 1 / 8 / 2 / 128 | 77.87 | 116.73 | 22.58 | **14.38** | 14.50 | — | 8.12× |
| Decode 2048 | 1 / 32 / 8 / 128 | 474.26 | 124.41 | 26.65 | 20.49 | 17.45 | **16.41** | 7.58× |
| Decode 4096 | 8 / 16 / 4 / 128 | 944.55 | 246.85 | 45.07 | **28.69** | 32.77 | 79.84 | 8.60× |

- **Prefill 256**　8.12× 包含更换计算路径和融合两部分收益。固定自定义 GEMM 后，将掩码、Softmax 和 FP16 转换合并，延迟从 22.58 降至 14.38 μs，单看融合加速 **1.57×**。与 cuBLAS 融合仅差 0.12 μs。
- **单 token Decode**　Online 在同一线程块内用 8 个 warp 分摊 KV。GQA Flash 让多个线程块分别计算 KV 片段，再合并结果。2048 用 16 段，4096 用 4 段。两组的 batch 和头数也不同，不能仅根据长度选择实现。

### PRO 6000 上的 kernel 时间线

![PRO 6000 上四组 Attention 的真实 kernel 时间线，比较自定义 GEMM、两种融合路径和 GQA Flash](docs/asset/pro6000/68cf425/pipeline.svg)

- **看融合**　Prefill 中，Custom 的三个橙色 kernel 合并为 Custom fused 的一个 `masked_softmax_half`，整次调用由 5 次发射减少到 3 次。
- **看归约**　Decode 4096 中，自定义融合路径将 PV 拆为 8 份，末尾的红色短条是 `finish_pv`。GQA Flash 的绿色与深灰色段分别是分段计算和最终合并。

图中每行从首个 kernel 对齐，保留执行间隙。每组独立缩放，组内共用比例尺。右侧标出 [Nsight Systems 三次调用](docs/asset/pro6000/68cf425/trace.csv) 中跨度居中的一次。性能对比以上方未开启分析器的计时为准。

<details>
<summary>RTX 4060 Laptop 同形状对照与时间线</summary>

同样四种形状下，4060 的两组 Prefill 都是 Online 快于分步，PRO 6000 则相反。两张卡的自定义融合路径在这两组 Prefill 中都快于 Online。

| 4060 GEMM 专项 | [分步](docs/asset/attention/rtx4060.csv) | Online | 自定义 GEMM | 自定义融合 | cuBLAS 融合 |
|---|---:|---:|---:|---:|---:|
| Prefill 128 | 100.47 | 74.96 | 61.12 | 56.59 | 61.11 |
| Prefill 256 | 242.77 | 213.36 | 75.08 | 41.35 | 46.12 |
| Decode 2048 | 395.28 | 114.46 | 50.79 | 43.11 | 49.68 |
| Decode 4096 | 1469.54 | 484.52 | 482.45 | 415.01 | 418.55 |

[4060 延迟图](docs/asset/attention/latency.svg) · [4060 时间线](docs/asset/attention/pipeline.svg) · [逐次发射数据](docs/asset/attention/timeline.csv) · [绘图脚本](benchmark/plot_attention.py)

</details>

### 独立 FP32 Softmax

[Block Online Softmax](src/attention/online_softmax.cu) 用整个线程块处理一行。下表只计 Softmax，加速比为 Warp 耗时除以 Block Online 耗时。

| 行 × 列 | PRO 6000 Warp | Block Online | 加速比 | 4060 Warp | Block Online | 加速比 |
|---|---:|---:|---:|---:|---:|---:|
| 32 × 2048 | 30.76 | 6.17 | **4.98×** | 30.38 | 8.80 | 3.45× |
| 128 × 4096 | 82.53 | 10.27 | **8.04×** | 89.98 | 14.34 | 6.28× |

[测试路径与计时范围](benchmark/README.md#attention-性能对比) · [4060 GEMM 专项](docs/asset/attention/timings.csv) · [4060 Softmax 与解码专项](docs/asset/attention/flash_decode.csv)

## GQA 分段搜索

### 单段与跨线程块分段

以下为两张卡各自默认配置下的单 token 测试。4060 的解码专项与上节 GEMM 专项分开采集，因此两批 Online 基线不同。两张卡上的单段 GQA 都慢于 Online，分段并计入最终归约后才取得加速。

| 解码专项 | Online | GQA 单段 | GQA Flash | 相对 Online |
|---|---:|---:|---:|---:|
| PRO 6000 · 2048 | 124.41 | 152.95 | 16.41 | 7.58× |
| 4060 · 2048 | 88.85 | 111.21 | 26.58 | 3.34× |
| PRO 6000 · 4096 | 246.85 | 301.72 | 79.84 | 3.09× |
| 4060 · 4096 | 505.31 | 554.19 | 381.88 | 1.32× |

### PRO 6000 的目标线程块数

在 `19a6489` 上单独扫描分段数后，**Decode 4096 的 GQA Flash 从 79.89 降到 22.37 μs**，快于同批自定义融合 GEMM 的 28.70 μs。上表保留原版默认配置的测量，以下加速比都取自这次扫描。

![两组单 token Attention 的 KV 分段数与延迟关系，红点为默认分段，绿点为 32 段](docs/asset/pro6000/19a6489/splits.svg)

扫描覆盖 32 个形状，每个形状实测 1–32 段。下表将五档目标线程块数按自动选段公式映射到实测点。最后一列为 32 个形状等权的几何平均加速比。

| 目标线程块数 | B=1，L=2048，KV=8 | B=8，L=4096，KV=4 | 相对默认 |
|---:|---:|---:|---:|
| 64 | 8 段 · 23.33 μs | 2 段 · 155.73 μs | 0.65× |
| 128（默认） | 16 段 · 16.41 μs | 4 段 · 79.89 μs | 1.00× |
| 256 | 32 段 · 12.33 μs | 8 段 · 43.37 μs | 1.37× |
| 512 | 32 段 · 12.33 μs | 16 段 · 26.69 μs | 1.57× |
| **1024** | **32 段 · 12.33 μs** | **32 段 · 22.37 μs** | **1.66×** |

在 [sm120.yaml](setting/device/sm120.yaml) 中试用 `flash_decode_target_ctas: 1024` 并保持 `flash_decode_splits: 0`，22 种形状快于默认，10 种选段相同。用原版程序重新编译[独立复测](docs/asset/pro6000/19a6489/confirm.csv)，两个用例分别为 12.31 和 22.54 μs。4096 的 32 段三轮耗时为 20.52、22.55、22.37 μs，轮间极差约 9.06%。仓库默认值仍为 128。

[全部分段计时](docs/asset/pro6000/19a6489/timings.csv) · [各形状的参数选择与最优点](docs/asset/pro6000/19a6489/comparison.csv)

[选段公式、工作区与复现步骤](benchmark/README.md#gqa-分段搜索)

## 算子融合

以下均取自 [PRO 6000 默认配置](docs/asset/pro6000/68cf425/three_run_stats.csv)。前两行包含投影，后面三行单独测对应算子。

| 对照 | 输入 | 拆分 | 打包或融合 | 加速比 |
|---|---|---:|---:|---:|
| 三次 GEMM → 打包 QKV | M=1，N=6144，K=4096 | 24.63 | 16.73 | 1.47× |
| WMMA + Bias + GELU | 同上 | 48.70 | 47.11 | 1.03× |
| RoPE + KV 写入 | B=2，S=1，已有 2047 个 token | 6.15 | 4.11 | 1.50× |
| SiLU × Up → SwiGLU | 128 × 11008 | 12.29 | 6.17 | 1.99× |
| Add + RMSNorm | 128 × 11008 | 18.44 | 18.46 | 1.00× |

[拆分与融合的控制变量](benchmark/README.md#算子融合) · [逐元素实现](src/pointwise/pointwise.cu) · [归一化实现](src/pointwise/norm.cu)

## Decoder 与 CUDA Graph

两层 FP16 Decoder（B=1，H=4，KV=2，D=32，FFN=256，词表大小 512）从 embedding 计到全部 logits，包含 KV 写入，排除采样和建图。末列比较普通融合在启用 Graph 前后的耗时。

| 场景 | 拆分 | 普通融合 | 普通融合 + Graph | GQA Flash | GQA Flash + Graph | 回放加速 |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 128 | 172.13 | 184.45 | **140.55** | — | — | 1.31× |
| Decode 1（前缀 128） | 172.08 | 106.57 | **59.00** | 123.00 | 77.22 | 1.81× |

短前缀 Decode 中，普通融合的 Graph 回放比 GQA Flash 回放快 18.22 μs。这里重复写入同一 KV 位置，不能据此推算连续生成的吞吐量。

固定普通融合 + Graph 路径，仅更换投影权重格式，W4A16 的单步耗时为 59.31，接近 FP16 的 59.00。Prefill 则从 140.55 增至 207.45。Decoder 的低比特权重走 `quant_linear`，独立的原生 FP4/FP8 MMA 与打包 QKV 测试没有接入这条路径。

[五种权重格式的对照](benchmark/README.md#decoder-与-cuda-graph) · [Decoder 源码](src/decoder/decoder.cu)

[复现 Decoder 测试](benchmark/README.md#decoder-与-cuda-graph)

## float 与 float4 全局内存读取延迟

在 RTX 4060 Laptop GPU（SM89，CUDA 12.9，Release）上，单个活跃线程预热后使用 `.ca` 读取时，`float4` 每条指令读取 16 字节，约需 **38 周期**。同一条件下 `float` 读取 4 字节，约需 **32 周期**。下表给出[三轮测试](docs/asset/load_latency.csv)各轮中位数的中位数，纳秒值随 GPU 频率变化。

| 缓存策略 | 活跃线程数 | float（周期 / ns） | float4（周期 / ns） |
|---|---:|---:|---:|
| `.ca` 允许使用 L1 | 1 | 32.00 / 12.16 | 37.97 / 14.49 |
| `.ca` 允许使用 L1 | 32 | 32.00 / 12.16 | 44.03 / 16.78 |
| `.cg` 绕过 L1 | 1 | 262.63 / 100.04 | 268.41 / 102.28 |
| `.cg` 绕过 L1 | 32 | 265.65 / 101.17 | 281.00 / 107.04 |

[微基准](benchmark/load_latency.cu)只启动一个 warp，相邻线程读取连续元素。每个线程先遍历一圈 31 个节点预热缓存，再用每次读出的地址发起下一次读取。每轮预热 5 对，采集 51 对样本，用 `clock64()` 对 16 条和 48 条相依读取分别计时，各累计 128 次，耗时差除以 `128 × (48 − 16)` 估算每条指令的延迟。用同一对样本的全局计时器和周期数换算纳秒。

SM89 反汇编确认计时段分别使用 `LDG.E` 和 `LDG.E.128`，后两个向量分量在计时结束后参与校验。满 warp 每条指令请求的有效数据分别为 128 和 512 字节。该实验测量小工作集的相依读取延迟，无法据此推算冷缓存显存延迟或多 warp 吞吐量。

```sh
cmake --preset rtx4060
cmake --build build/rtx4060 --target bench_load_latency
build/rtx4060/benchmark/bench_load_latency
ctest --test-dir build/rtx4060 -R '^gpu_load_latency$' --output-on-failure
```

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

[设备文件](setting/device/) 中的同名参数优先于 [通用内核参数](setting/kernels.yaml)，修改后重新构建。[运行配置](setting/runtime.yaml) 控制输入形状和计时次数，可用 `--config FILE` 临时覆盖。详见 [参数表与配置优先级](benchmark/README.md#设备与内核配置)。

## 代码地图

调用 Decoder 时包含 `cuops/ops/decoder.h` 并链接 `cuops_transformer`。SM120a 原生 FP4 单独链接 `cuops_fp4_sm120a`。

[公开接口](include/cuops/ops/) · [设备端基础操作](include/cuops/primitives/) · [架构相关 PTX](include/cuops/arch/) · [CPU 与 GPU 测试](tests/)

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
