# cuOps 实验复现指南

从仓库根目录运行命令。按[主页](../README.md)的六组实验选择程序，先做数值检查，再对照同一批次的 CSV。只看历史数据可直接跳到[数据索引](#数据索引)。

| 实验 | 程序 | 要比较的对象 |
|---|---|---|
| [GEMM 与矩阵形状](#gemm-与矩阵形状) | [bench_linear](linear.cu) | FP32/BF16/FP16 cuBLAS、手写 WMMA、可选 CUTLASS |
| [量化与低精度 MMA](#量化与低精度-mma) | [study_quant](quant_study.cpp) · [bench_quant](quant.cu) · [bench_mma](mma.cu) · [bench_fp4_sm120a](fp4_sm120a.cu) | 权重压缩、点积解码、INT8/FP8 MMA、块缩放 FP4 |
| [Attention 性能对比](#attention-性能对比) | [bench_attention](attention.cu) | 独立 Softmax、分步、Online、不同 GEMM 与融合 |
| [GQA 分段搜索](#gqa-分段搜索) | [bench_attention](attention.cu) · [scan.cu](../docs/asset/pro6000/19a6489/scan.cu) | 单段、多段、目标线程块数 |
| [算子融合](#算子融合) | [bench_linear](linear.cu) · [bench_pointwise](pointwise.cu) · [bench_attention](attention.cu) | QKV、Bias + GELU、SwiGLU、残差归一化、RoPE + KV |
| [Decoder 与 CUDA Graph](#decoder-与-cuda-graph) | [bench_decoder](decoder.cu) | 五种权重格式、两种解码路径、Graph 回放 |

[构建与运行](#构建与运行) · [设备参数](#设备与内核配置) · [计时规则](#如何读-csv) · [分析器](#分析器与正确性检查)

## 构建与运行

CPU 对照测试与量化误差实验使用 CMake 3.25+、C++17 和 yaml-cpp 0.8，无需 CUDA 或 Python。缺少 yaml-cpp 时 CMake 会下载源码，离线可指定 `-DFETCHCONTENT_SOURCE_DIR_YAML-CPP=/path/to/yaml-cpp`。

| 预设 | CUDA 目标 | 说明 |
|---|---|---|
| cpu | 无 | C++ 对照测试和量化实验 |
| a800 | 80 | CUDA 12.0+，不发射原生 FP8/FP4 MMA |
| rtx4060 | 89 | CUDA 12.0+，FP8 MMA 需要 CUDA 12.4+ |
| pro6000 | 120 | CUDA 12.8+，另生成独立的 120a FP4 可执行文件 |
| dual | 80 和 120 | CUDA 12.8+，默认仅包含两卡均可启动的程序 |

### CPU 校验

```sh
cmake --preset cpu
cmake --build build/cpu --parallel 4
ctest --test-dir build/cpu --output-on-failure
build/cpu/benchmark/study_quant > /tmp/cuops-study.csv
```

### GPU 全套测试

Linux 上需要匹配的驱动、nvcc、cuBLAS 和 NVTX3 头文件。按设备选择预设。示例中 `--quick` 采用小形状，`--check-only` 只校验，不生成计时 CSV。去掉 `--quick` 会运行 quick 和 extra 两组输入。

```sh
benchmark/run.sh pro6000 --quick --check-only
benchmark/run.sh pro6000 --warmup 10 --repeats 50 --samples 21
# 可选 CUTLASS 基线，指向源码根目录
CUTLASS_ROOT=/path/to/cutlass JOBS=2 benchmark/run.sh rtx4060 --quick
```

[run.sh](run.sh) 依次构建、运行 CPU 测试并串行执行 GPU 套件。每次在 `benchmark/results/` 下新建目录，保存设备、Git 状态、构建选项、YAML、生成的 `kernels.hpp` 与各程序日志。计时成功后合并为 `all.csv`，失败时保留未完成的 `.part`。该目录默认被 Git 忽略。

### 单独运行程序

下文的 `$bin` 指向这里生成的可执行文件目录。`ctest` 还会运行 Conv1D、ReLU、[线程分块示例](thread_tiling.cu)和 [Attention 边界形状](../tests/attention_gemm.yaml)，它们不计入全套性能表。

```sh
cmake --preset pro6000
cmake --build build/pro6000 --parallel 4
ctest --test-dir build/pro6000 --output-on-failure
bin=build/pro6000/benchmark
"$bin/bench_attention" --quick --check-only --config tests/attention_gemm.yaml
```

## 设备与内核配置

单卡预设分别读取 [sm80.yaml](../setting/device/sm80.yaml)、[sm89.yaml](../setting/device/sm89.yaml) 和 [sm120.yaml](../setting/device/sm120.yaml)。设备文件里的同名参数优先于 [kernels.yaml](../setting/kernels.yaml)。例如只调 PRO 6000 时，可在 `sm120.yaml` 中添加以下两行，再运行 `benchmark/run.sh pro6000` 重新构建。示例值仅供测试。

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
| `mma_warps` | 4 | 每个线程块中的 warp 数，影响 INT8、FP8 和 SM120a FP4 MMA |

[runtime.yaml](../setting/runtime.yaml) 控制输入形状、模型参数和计时次数，修改后下次启动生效。用 `--config FILE` 可临时覆盖部分运行参数。切换旧构建目录时，如缓存仍指向 `setting/conv` 或旧架构，先运行 `cmake --fresh --preset pro6000`。原生 FP4 仍由 SM120a 独立目标构建。

## 如何读 CSV

[bench.cuh](bench.cuh) 在同一非阻塞 stream 上使用 CUDA Event。一个样本是连续 repeats 次完整调用的总时长除以 repeats，单位为微秒。每组记录 min、median 和最近秩 P90。默认 warmup=5、repeats=20、samples=7，此时 P90 等于最大样本。quick 默认均为 1，只用于冒烟检查。主机和设备间的数据传输、CPU 校验、内存分配都在计时之外。

事件之间可能包含主机发射不足导致的空闲、cuBLAS 查询、MMA 可用性检查、CUTLASS 参数检查和初始化带来的提交间隔。测量目标是重复调用接口的设备时间区间。计时循环复用同一组缓冲区，可能受 L2 缓存影响。只有明确标为扫描的实验改变分段数或内核参数。

按 `op, variant, shape` 匹配各轮，取三个 `median_us` 的中位数。每组内的平均耗时构成样本，P90 描述这些样本而非单次调用。`run_spread_pct` 或 `spread_pct` 等于三轮中位数的极差除以其中位数再乘 100。`median_of_run_p90_us` 是三个 P90 的中位数。比较收益时，先固定输入与输出、计算路径和计时边界，再用基线延迟除以候选延迟。

## GEMM 与矩阵形状

[返回实验结论](../README.md#gemm-与矩阵形状)

对 X[M,K] 与 W[N,K] 做行主序投影。每种精度独立建立 CPU 参考。`linear` 的 `wmma_scalar` 与 `wmma_async` 使用相同 FP16 输入，异步路径要求 K 能被 8 整除。可选 CUTLASS 路径要求 N、K 均为 8 的倍数。`linear_bias_gelu` 和 `qkv` 单列，避免把额外操作混入纯 GEMM。

### PRO 6000 形状扫描

以下命令测试当前实现。复现历史 default 批次时，请在 `19a6489` 副本中运行并将 `cfg` 改为当前实验数据目录的绝对路径。使用独立构建目录，避免复用启用了 CUTLASS 的旧缓存。这里的 `--quick` 只选择 YAML 中的 quick 形状，命令行显式指定正式计时次数。

```sh
cfg=docs/asset/pro6000/19a6489
cmake --preset pro6000 -B build/gemm-study -DCUTLASS_ROOT=""
cmake --build build/gemm-study --target bench_linear bench_mma bench_fp4_sm120a --parallel 8
out=$(mktemp -d)
for i in 1 2 3; do
    for op in linear mma fp4_sm120a; do
        build/gemm-study/benchmark/bench_$op --quick --config "$cfg/shapes.yaml" \
            --warmup 10 --samples 21 --repeats 50 > "$out/$op-$i.csv" 2> "$out/$op-$i.log" || break 2
    done
done
echo "$out"
```

[gemm.csv](../docs/asset/pro6000/19a6489/gemm.csv) 中 `suite` 区分三批测试。有效 TFLOP/s 按 2MNK 除以中位延迟（μs）再除以 10⁶ 计算。分子只计矩阵乘法，分母包含对应路径的解码、缩放或融合后处理。不能把结果当成 Tensor Core 峰值。

[默认形状](../docs/asset/pro6000/19a6489/shapes.yaml) 固定 N=K=1024 扫描 M=16、32、64、128、256、512，另有四种 M=128 的形状。比较相同计算量时选 N×K 为 4096×1024、2048×2048、1024×4096 的三行。

## 量化与低精度 MMA

[返回实验结论](../README.md#量化与低精度-mma)

### CPU 合成模型

[quant_study.cpp](quant_study.cpp) 使用种子 17 的随机两层模型、129 个 token 和 512 维输出。CPU 量化再还原权重，参考前向保留 FP32 中间张量。相对 L2 为 ‖logits_q − logits_dense‖₂ / ‖logits_dense‖₂。压缩倍数仅计算投影权重和 LM head，分母包含打包填充和 FP32 缩放值。

[量化误差表](quant_study.csv) 中 G=32 的 INT4 编码占 180224 B，缩放占 45056 B，FP16 原始投影占 720896 B，得到 3.2 倍压缩。相对 L2 约 7.67%，129 个位置有 21 个 top-1 改变。权重分布是刻意构造的离散均匀分布，不能由此排列真实模型的量化质量。

### 权重与激活量化

```sh
"$bin/bench_quant" --warmup 10 --repeats 50 --samples 21
"$bin/bench_mma" --warmup 10 --repeats 50 --samples 21
"$bin/bench_fp4_sm120a" --warmup 10 --repeats 50 --samples 21
```

| 程序 | 控制变量与输入 | 计时边界 |
|---|---|---|
| [bench_quant](quant.cu) | 对应的 CPU 编码、scale 和还原结果逐项核对。含奇数 K、奇数组和全零组 | 权重量化单列。每次还原 W + cuBLAS 对比直接解码点积。DP4A 另测已量化输入和每次动态量化 X 两种边界 |
| [bench_mma](mma.cu) | X 和 W 均离线量化，每行一个 FP32 scale。INT8 或 E4M3 | 16×8×32 warp MMA 对比两侧反量化 + FP16 GEMM，INT8 另测 DP4A。FP8 需要 SM89+ 的编译映像和 CUDA 12.4+，在 A800 上明确跳过 |
| [bench_fp4_sm120a](fp4_sm120a.cu) | M、N、K 为 16、8、64 的倍数。两侧每 16 个 E2M1 共享 UE4M3，张量级系数固定为 1 | 预解码的 FP16 GEMM、每次解码两侧再 GEMM、原生块缩放 16×8×64 MMA，均写 FP32。排除 CPU 校准与打包 |

`quantize_weight` 单计权重编码，`quant_linear` 比较量化后的投影。以 [PRO 6000 全套结果](../docs/asset/pro6000/68cf425/three_run_stats.csv) 中 M=128、N=1536、K=1024 的逐行 INT8 为例，`mma_int8` 的 DP4A 为 68.13 μs，MMA 为 40.69 μs，两侧还原后再调用 FP16 cuBLAS 为 20.49 μs。不要与分组量化或在线量化 X 的时间混用。

### 当前 FP8 自动分派

[`mma_linear`](../src/gemm/mma.cu) 对完整的 16 × 8 × 32 分块且 X、W 起始地址均按 4 字节对齐的 FP8 输入使用 32 位读取，CSV 标为 `m16n8k32_aligned`。其他 FP8 输入和 INT8 使用 `m16n8k32`。`bench_mma` 对同一组 FP8 操作数检查对齐、X 偏移一字节和 W 偏移一字节三种布局，还会计时预解码的 `predecoded_fp16_cublas`。

```sh
cmake --preset pro6000
cmake --build build/pro6000 --target bench_mma --parallel 4
ctest --test-dir build/pro6000 -R "^gpu_mma$" --output-on-failure
compute-sanitizer --tool memcheck --error-exitcode 1 build/pro6000/benchmark/bench_mma --quick --check-only
```

### FP4 与 FP8 的 warp 扫描及对齐读取

以下数据来自基于 `19a6489` 的独立实验。历史 CSV 中两种 FP8 MMA 都标为 `m16n8k32`，用 `suite` 区分。当前版本按输入自动分派，计时条目数与历史记录不同。

| 批次 | 实验设置 | 每轮计时条目 |
|---|---|---:|
| default | 形状扫描中的三个程序，10 种 M/N/K 组合，不启用 CUTLASS | 150 |
| sweep | 使用 [warps.yaml](../docs/asset/pro6000/19a6489/warps.yaml)，将 `mma_warps` 分别设为 1、2、4、8、16 并重新编译，测试 FP4、通用 FP8 和预解码对照 | 120 |
| aligned | 使用 [shapes.yaml](../docs/asset/pro6000/19a6489/shapes.yaml) 和默认 4 个 warp，仅测试 FP8 对齐读取与两种 cuBLAS 对照 | 30 |

FP8 使用 E4M3 输入、FP32 累加和 FP16 输出。FP4 使用 E2M1 输入、UE4M3 块缩放和 FP32 输出。独立编译 FP4 时使用 `--generate-code=arch=compute_120a,code=sm_120a`。

三批共 900 个计时条目、1080 项数值检查通过，包括 FP4 操作数解码检查。对齐版另用 `warps.yaml` 的 4 种形状运行 Compute Sanitizer memcheck，报告 0 个错误。反汇编确认 FP8 和 FP4 分别包含 `QMMA.16832.F32.E4M3.E4M3` 与 `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`。实验覆盖固定缓冲区上的重复调用，未测在线量化或完整生成。

## Attention 性能对比

[返回实验结论](../README.md#attention-性能对比)

### 比较标量加载与向量化加载

[gemm.cu](../src/gemm/gemm.cu) 中的 `thread_tiled_gemm(batch, stream, vectorized_load)` 默认使用标量加载（`thread_tile`），传入 `true` 启用向量化加载（`thread_tile_vectorized`）。两条路径共用 64×64×16 分块、每线程 4×4 累加和标量写回。向量化路径由前 128 个线程加载 A，后 128 个线程加载 B。每个线程沿物理行读取 8 个 FP16，完整且地址按 16 字节对齐时使用 `uint4`，否则逐元素读取并对越界位置补零。转置 B 时在写入共享内存时调整布局。

在相同形状下分别比较 `attention_qk`、`attention_pv` 和完整 `attention` 的两条路径。历史 CSV 仅包含标量加载的 `thread_tile` 数据。可先运行下列检查，再单独计时。

```sh
cmake --build build/pro6000 --target demo_thread_tiling bench_attention --parallel 4
ctest --test-dir build/pro6000 -R 'gpu_(thread_tiling|attention)' --output-on-failure
compute-sanitizer --tool memcheck --error-exitcode 1 build/pro6000/benchmark/demo_thread_tiling
```

```sh
build/pro6000/benchmark/bench_attention --warmup 10 --repeats 50 --samples 21
```

`softmax` 对固定 FP32 输入分别计时 `warp` 和 `block_online`。完整 `attention` 从 FP16 Q/K/V 计到输出，含因果掩码、归一化、PV 和末尾归约。`attention_qk`、`attention_pv` 是独立微基准，后者复用相同的 cuBLAS 概率输入，不能直接相加替代完整 Attention。

- [Block Online Softmax](../src/attention/online_softmax.cu) 每个 CTA 处理一行，默认 128 个线程每轮处理 512 列。第一遍按块更新最大值和归一化分母，第二遍写回概率。允许输入输出指针相同，全为负无穷的行输出零。

分步 `materialized` 依次执行打分、Softmax 和加权求和。`online` 不写出完整分数矩阵。GEMM 专项还比较原始 GEMM、线程分块、WMMA、MMA、自定义与 cuBLAS 路径。KV 长度为 128、256、2048、4096 时额外测 `custom_fused` 与 `cublas_fused`。控制 GEMM 后端不变，再比较融合前后。

### 4060 两批实验

以下以当前程序运行相同的两组计时参数。历史结果对应的提交见[数据索引](#数据索引)。GEMM 专项与解码专项分别使用自己的 Online 基线。

```sh
cmake --preset rtx4060
cmake --build build/rtx4060 --target bench_attention bench_decoder
ctest --test-dir build/rtx4060 -R "gpu_(attention|decoder)" --output-on-failure
out=$(mktemp -d)
for i in 1 2 3; do
    build/rtx4060/benchmark/bench_attention --warmup 10 --samples 15 --repeats 50 > "$out/gemm-$i.csv" || break
    build/rtx4060/benchmark/bench_attention --warmup 10 --samples 11 --repeats 30 > "$out/decode-$i.csv" || break
done
```

## GQA 分段搜索

[返回实验结论](../README.md#gqa-分段搜索)

[GQA Flash-Decoding](../src/attention/flash_decode.cu) 用连续的 KV 分段和 64 个 token 的小块，每个 CTA 为同一 KV 头的最多 4 个查询头计算 QK、在线归一化和 PV。D=128、每组查询头数为 4 的倍数且 Q/K 满足 16 字节对齐时，QK 使用 Tensor Core。其余形状使用 SIMT，支持 D=1…256。各段共享同一套[在线归一化规则](../include/cuops/primitives/online_softmax.cuh)。

多段时，`gqa_split_kernel` 按查询头写出各段的 FP32 分子向量、最大值和分母。`gqa_merge_kernel` 以所有段的最大值为基准，按 `exp(段最大值 - 全局最大值)` 重缩放各段分子与分母，分别求和后相除。工作区为 `B × H × splits × (D + 2)` 个 float，无需写出整行分数或概率。单段直接输出，工作区为零。

调用者按 [Attention 接口](../include/cuops/ops/attention.h) 在计时或 CUDA Graph 捕获前分配工作区。K/V 布局为 `[B, capacity, KV, D]`，读取前 L 个 token。以下示例的 `scratch` 指向至少 `n` 个 float 的独立设备内存，n 为零时可传空指针。

```cpp
namespace tf = cuops::tf;
tf::block_online_softmax(logits, probabilities, rows, cols, stream);
const int splits = tf::flash_decode_splits(B, H, KV, L);
const auto n = tf::flash_decode_workspace_floats(B, H, D, splits);
tf::FlashDecodeWorkspace flash{scratch, n, splits};
tf::flash_decode(q, k, v, out, B, L, H, KV, D, flash, stream, capacity);
```

[Decoder](../src/decoder/decoder.cu) 默认保留 Online 路径。单 token 解码时用 `L = offset + 1` 计算分段数，将最后两个参数设为 `nullptr, flash` 即可启用。不同层在同一 stream 上复用工作区。[Decoder 测试](decoder.cu) 覆盖直接执行及 CUDA Graph 回放。

### 目标线程块数与实际分段

[扫描程序](../docs/asset/pro6000/19a6489/scan.cu) 固定 D=128，交叉测试 B ∈ {1, 2, 4, 8}、L ∈ {512, 1024, 2048, 4096} 和 H/KV ∈ {32/8, 16/4}。每个形状都测 1–32 段，包含最终归约。三轮分别按正序、倒序和固定置换执行，每轮预热 10 次，21 组 × 50 次。

每个 KV 头对应 4 个查询头，此时主核线程块数为 B × KV × 分段数。[自动选段](../src/attention/flash_decode.cu) 将目标线程块数除以 B × KV 后向下取整，再限制到 1 至 min(32, ⌊L/64⌋)。[参数对照表](../docs/asset/pro6000/19a6489/comparison.csv) 按这个公式查找实测值，主页的加速比对 32 种形状取等权几何平均。

为避免覆盖工作区，下面将当前提交的源码导出到临时目录，只在副本里替换测试入口。`scan.cu` 直接调用 `flash_decode`，预分配 32 段工作区。请先确保本地 [扫描源码](../docs/asset/pro6000/19a6489/scan.cu) 存在。

```sh
(
    set -e
    tmp=$(mktemp -d)
    git archive HEAD CMakeLists.txt CMakePresets.json cmake include setting src tests benchmark | tar -x -C "$tmp"
    cp docs/asset/pro6000/19a6489/scan.cu "$tmp/benchmark/attention.cu"
    cd "$tmp"
    cmake --preset pro6000
    cmake --build build/pro6000 --target bench_attention --parallel 4
    for i in 1 2 3; do
        ROUND=$i build/pro6000/benchmark/bench_attention --quick --warmup 10 --repeats 50 --samples 21 > "scan-$i.csv" 2> "scan-$i.log"
    done
    echo "$tmp"
)
```

每轮 1024 个分段用例、32 个 Online 和 16 个融合 GEMM 对照均经 CPU 验算。融合 GEMM 只测 L=2048、4096。五档目标通过选段公式查表，只有 1024 档另用原版程序与临时设备配置复测两种形状，64 项数值检查通过。[参数表](../docs/asset/pro6000/19a6489/comparison.csv) 的 `within_3pct_min_splits` 表示耗时不超过该形状最低值 1.03 倍的最小分段数。

## 算子融合

[返回实验结论](../README.md#算子融合)

从全套计时表按下列算子和形状筛选。完整 Decoder 会分别发射 Q、K、V 投影，打包 QKV 的收益只适用于独立实验。

| 程序 | CSV 算子 | 计时范围 |
|---|---|---|
| [bench_linear](linear.cu) | `qkv`、`linear_bias_gelu` | Q:K:V = 4:1:1，三次和一次投影使用相同行跨度。Bias + tanh GELU 两条路径都包含完整投影 |
| [bench_pointwise](pointwise.cu) | `add_rms_norm`、`swiglu` | 比较两次与一次发射，残差和归一化输出分别检查。另测 LayerNorm、Embedding、greedy |
| [bench_attention](attention.cu) | `rope_kv` | 比较 RoPE 与 KV 写入的分步和融合，重复调用不累积旋转，独立于 Attention 本体 |

## Decoder 与 CUDA Graph

[返回实验结论](../README.md#decoder-与-cuda-graph)

```sh
build/pro6000/benchmark/bench_decoder --warmup 10 --repeats 50 --samples 21
```

| 程序 | 控制变量与输入 | 计时边界 |
|---|---|---|
| [bench_decoder](decoder.cu) | 两层因果解码器，FP16、W8A16、W4A16、E4M3-A16、E2M1-A16。小形状为 B=2、S=6+1，大形状为 B=1、S=128+1 | 每种权重分别比较拆分、融合、融合 Graph 回放。包含 embedding 至全部 logits、KV 写入，不含分配、权重打包、采样及 Graph 建图 |

大形状用于对比路径，包含单 token、小批量和多 token 场景，规模受 CPU 全量验算成本限制。单步回放重复覆盖同一个缓存位置。每次首轮验证会污染工作区及待写 KV 切片以排除旧结果，保留前缀。CPU 独立重算整个序列，按 batch 和位置截取预期 logits。输入有限，稠密路径和量化路径均允许浮点舍入误差。容差在各 .cu 的 `check` 调用中声明。

单 token 的 `gqa_flash` 和 `gqa_flash_graph` 分别与 `fused` 和 `fused_graph` 比较。单看 Graph 收益时固定 Attention 路径。以下两组均为 [PRO 6000 默认测试](../docs/asset/pro6000/68cf425/three_run_stats.csv) 的普通融合 Graph 回放，单位为 μs。

| B=1 | FP16 | W8A16 | W4A16 | E4M3-A16 | E2M1-A16 |
|---|---:|---:|---:|---:|---:|
| Prefill 128 | 140.55 | 217.57 | 207.45 | 219.14 | 219.34 |
| Decode 1，前缀 128 | 59.00 | 65.33 | 59.31 | 65.29 | 61.40 |

## 分析器与正确性检查

```sh
bin=build/pro6000/benchmark
compute-sanitizer --tool memcheck "$bin/bench_decoder" --quick
compute-sanitizer --tool racecheck "$bin/bench_linear" --quick
nsys profile --trace=cuda,nvtx -o decoder "$bin/bench_decoder" --quick
ncu --set basic -k regex:project "$bin/bench_mma" --quick
cuobjdump --list-elf "$bin/bench_mma"
cuobjdump --dump-sass "$bin/bench_fp4_sm120a"
```

先在 Systems 中找 `op/variant/shape` 下的 `warmup` 和 `timed` 范围。再在 Compute 中检查目标 kernel 的访存、占用率和指令。分析器运行与正式计时分开。

在 Nsight Systems 中查找 `attention/gqa_flash` 下的 `timed` 范围。多段解码依次发射 `gqa_split_kernel` 和 `gqa_merge_kernel`，单段对照 `attention/gqa_single` 只发射前者。独立 Softmax 对照使用 `softmax/warp` 和 `softmax/block_online`。

## 数据索引

[CPU 量化误差](quant_study.csv) 只记录压缩倍数、logits 误差和 top-1 变化。下表列出 GPU 延迟实验。

| 实验与数据 | 主要对照 | 每轮组数 × 每组调用次数 |
|---|---|---:|
| [PRO 6000 · `68cf425`](../docs/asset/pro6000/68cf425/three_run_stats.csv) | 7 个程序、416 组配置，覆盖 Attention、Softmax、线性层、逐元素算子、量化、MMA、原生 FP4 和两层 Decoder | 21 × 50 |
| [4060 Laptop · GEMM 专项 · `5fe13af`](../docs/asset/attention/timings.csv) | 4 种 Attention 形状，每种 8 条路径，比较 GEMM 实现和中间算子融合 | 15 × 50 |
| [4060 Laptop · 解码专项 · `3c5d4db`](../docs/asset/attention/flash_decode.csv) | 独立 FP32 Softmax、单 token GQA 的单段与跨线程块分段实现 | 11 × 30 |
| [PRO 6000 · GQA 扫描 · `19a6489`](../docs/asset/pro6000/19a6489/timings.csv) | 每轮 1072 项，另有 [YAML 单轮复测](../docs/asset/pro6000/19a6489/confirm.csv) | 21 × 50 |
| [PRO 6000 · GEMM 专项 · `19a6489`](../docs/asset/pro6000/19a6489/gemm.csv) | 每轮基础 150 项、warp 扫描 120 项、对齐读取 30 项 | 21 × 50 |
| [PRO 6000 · 早期版本 · `0eb62f1`](../docs/asset/pro6000/three_run_stats.csv) | 每轮 252 项，保留旧版路径对照 | 21 × 50 |

各批正式计时均预热 10 次，运行三轮。4060 Laptop 使用 SM89、CUDA 12.9。2026-12-24 在 RTX PRO 6000 Blackwell Server Edition（188 个 SM，驱动 580.82.09，CUDA 13.0.88）上测试 `19a6489`。另有 RTX 6000D 的本地历史记录（`1f0e923`，单轮 252 项），不并入 PRO 6000 的三轮统计。

### PRO 6000 实测记录

2026-12-24 在 NVIDIA RTX PRO 6000 Blackwell Server Edition（SM120）上串行运行三轮完整测试。源码为 `68cf425`，驱动 590.44.01，CUDA 13.0.88，GCC 11.4.0，CMake 3.31.6，CUTLASS 4.2.1，yaml-cpp 0.8.0。Release 构建，通用算子使用 SM120，原生块缩放 FP4 单独使用 SM120a。

```sh
# CUTLASS_ROOT 指向本地 CUTLASS 4.2.1 源码根目录
export CUTLASS_ROOT=/path/to/cutlass-4.2.1
for run in 1 2 3; do
    CUDA_VISIBLE_DEVICES=0 benchmark/run.sh pro6000 --warmup 10 --repeats 50 --samples 21 || break
done
```

- **正确性**　CTest 的 9 项 CPU 和 11 项 GPU 测试全部通过。每轮 444 项数值检查通过，0 项失败。另用 Compute Sanitizer memcheck 检查 7 个程序，均为 0 个错误。memcheck 使用 quick 输入，Attention 额外载入 [attention_gemm.yaml](../tests/attention_gemm.yaml)。

- **计时**　每轮 416 个条目，三轮共 1248 条。按 `op, variant, shape` 匹配，取各轮 `median_us` 的中位数作为[主页](../README.md#attention-性能对比)延迟。[汇总表](../docs/asset/pro6000/68cf425/three_run_stats.csv) 中 `run_spread_pct` 为三轮中位数的极差除以其中位数再乘 100，`median_of_run_p90_us` 为三个 P90 的中位数。
- **设备配置覆盖**　独立构建将 `gemm_prefill_tile` 改为 32、`gemm_pv_split_min_length` 改为 2048、`softmax_threads` 和 `softmax_items` 改为 256 和 2、`flash_decode_splits` 固定为 8。Attention 124 项和 Decoder 80 项检查通过。两组长序列都按 8 段执行。此配置只验证正确性，正式计时使用默认配置。
- **分析器**　Nsight Systems 2025.3.1 单独采集 7 个程序。[时间线数据](../docs/asset/pro6000/68cf425/trace.csv) 通过 CUDA Runtime 的 correlation ID 匹配 NVTX `timed` 内发射的 kernel。每条路径预热 1 次、计时 3 次，按首个 kernel 开始至最后一个结束的跨度选取中间一次。Nsight Compute 返回 `ERR_NVGPUCTRPERM`，未取得硬件计数器数据。
- **环境记录**　正式测试前曾出现显存占用 0 MiB、GPU 利用率 100% 的读数，未确认独占性。GCC 在 [CPU 无效范围测试](../tests/attention_cpu.cpp#L61) 上给出拷贝越界警告，该用例预期在复制前抛出异常，测试通过。

### 旧版对照 · `0eb62f1`

同日较早的测试使用驱动 580.82.09，每轮 CPU 7/7 通过、GPU 数值检查 340 项通过，7 个程序的 memcheck 均为 0 个错误。[旧版计时表](../docs/asset/pro6000/three_run_stats.csv) 包含 252 组配置，其中 61 组轮间极差超过中位数的 5%。[旧版时间线](../docs/asset/pro6000/pipeline.svg)和[逐次发射数据](../docs/asset/attention/trace.csv)仅对比分步与 Online，未包含新增的融合 GEMM 和 GQA Flash-Decoding。

<details>
<summary>早期 CPU、离线 CUDA 构建和反汇编记录</summary>

2026-12-15 在本地 macOS 上运行了 CPU Release 测试和带 AddressSanitizer、UndefinedBehaviorSanitizer 的测试，均为 7/7 通过。另用本机临时 Linux arm64 环境进行离线构建，工具链为 CMake 3.31.6、GCC 12.2、nvcc 12.8.93。a800、pro6000 和 dual 分别编译、链接通过，CPU 测试各 7/7 通过。pro6000 与 dual 启用 CUTLASS 4.2.1，a800 使用默认无 CUTLASS 路径。未验证其他 CUDA 版本。

本地 `cuobjdump --list-elf` 显示 dual 的六个程序各有 SM80 与 SM120 映像，独立的 FP4 程序只有 SM120a 映像。用 `cuobjdump --dump-sass` 加 nvdisasm 读取以下助记符。

| 源程序 | 对应映像 | 观察到的机器指令 |
|---|---|---|
| linear | SM80 | `LDGSTS.E.BYPASS.128`、`HMMA.16816.F32` |
| mma | SM80 | `IMMA.16832.S8.S8` |
| mma | SM120 | `QMMA.16832.F32.E4M3.E4M3` |
| fp4_sm120a | SM120a | `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` |

以上仅为离线构建与反汇编结果，无法据此判断实际发射数量或硬件利用率。

</details>

## 参考与实现选择

- [CUTLASS Efficient GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html) 提供 CTA、warp、指令和 epilogue 的分层思路。可选对照直接实例化 [CUTLASS v4.2.1 的 device::Gemm](https://github.com/NVIDIA/cutlass/blob/v4.2.1/include/cutlass/gemm/device/gemm.h)，要求 N、K 可被 8 整除。
- [fuse 的注意力融合边界](https://github.com/CyberSecurityErial/fuse/blob/main/benchmarks/sm103/ATTENTION_FUSION.md) 帮助确定 RoPE 的位置、完整隐藏维归约与保留残差的要求。对应实现为单卡的 `rope_append_kv` 与 `add_rms_norm`。
- [PTX ISA 8.7](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html) 和 [CuTe 的 SM120 traits](https://github.com/NVIDIA/cutlass/blob/v4.2.1/include/cute/atom/mma_traits_sm120.hpp#L136-L163) 用于核对寄存器分配与缩放因子布局。通用 FP4 权重解码与原生 120a 块缩放路径的格式不同，不能直接交换缓存。
