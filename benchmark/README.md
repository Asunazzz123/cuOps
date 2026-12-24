# Transformer 实验说明

所有命令从仓库根目录执行。机器无需安装 Python 包。用 CMake 3.25+、C++17、NVIDIA nvcc 和包含 cuBLAS、NVTX3 头文件的 CUDA Toolkit。预设会把文件写入 `build/<预设名>/`。

| 预设 | CUDA 目标 | 说明 |
|---|---|---|
| cpu | 无 | C++ 对照测试和量化实验 |
| a800 | 80 | CUDA 12.0+，不发射原生 FP8/FP4 MMA |
| rtx4060 | 89 | RTX 4060 / Laptop，CUDA 12.0+，12.4+ 可运行 FP8 MMA |
| pro6000 | 120 | CUDA 12.8+，另生成独立的 120a FP4 可执行文件 |
| dual | 80 和 120 | CUDA 12.8+，默认仅包含两卡均可启动的程序 |

## 复现

```sh
# 确认设备与工具链
nvidia-smi
nvcc --version

# 在目标卡上选择对应的一行。先跑 quick，再测完整形状
CUDA_VISIBLE_DEVICES=0 benchmark/run.sh pro6000 --quick
CUDA_VISIBLE_DEVICES=0 benchmark/run.sh rtx4060 --quick
CUDA_VISIBLE_DEVICES=0 benchmark/run.sh pro6000 --warmup 10 --repeats 50 --samples 21
CUDA_VISIBLE_DEVICES=0 benchmark/run.sh a800 --warmup 10 --repeats 50 --samples 21

# 已有本地 CUTLASS checkout 时，加入一个 Sm80 TensorOp 对照
CUTLASS_ROOT=/path/to/cutlass JOBS=2 benchmark/run.sh dual --quick
```

脚本串行执行各套实验，记录 Git 状态、GPU、CUDA 和 CMake 信息。数值校验结果、跳过原因和误差写入各自的 .log。一个套件失败会返回非零，失败的输出保留为 .part。全部成功才生成 all.csv。建议同一块空闲卡上重复三遍，分开保存并检查波动。不要将不同设备或不同精度的比值当成一次融合的收益。

脚本会把设备、内核、运行时配置及可选的 `--config` 覆盖文件复制到结果目录。形状和计时默认值见 [runtime.yaml](../setting/runtime.yaml)，覆盖示例见 [YAML 配置说明](../README.md#yaml-配置)。仅调试一个算子时可直接构建并运行对应目标。

```sh
cmake --preset pro6000
cmake --build build/pro6000 --parallel 2
ctest --test-dir build/pro6000 -L gpu --output-on-failure
build/pro6000/benchmark/bench_decoder --quick
build/pro6000/benchmark/bench_quant --samples 21 > quant.csv
```

## 对照实验

| 程序 | 控制变量与输入 | 计时边界 |
|---|---|---|
| [bench_linear](linear.cu) | 同一 X[M,K]、W[N,K]，单独按输入精度建立 CPU 参考 | cuBLAS、WMMA 标量与异步、可选 CUTLASS。Q:K:V = 4:1:1 的打包投影与 3 次 GEMM 都输出相同行跨度。Bias + tanh GELU 对比包含完整投影 |
| [bench_pointwise](pointwise.cu) | 检查残差值和归一化输出，含奇数列和并列最大值 | Add + RMS、SiLU + 乘法分别对比 2 次和 1 次发射。另测 LayerNorm、embedding、greedy |
| [bench_attention](attention.cu) | [B,S,H,D]，KV 步长按容量计算，含双向 MHA、分段 GQA、单步 MQA、D=13/48/65/256 | 拆分、在线融合、自定义 GEMM 和 cuBLAS 四种 attention。RoPE + 缓存写入独立对照，输入不跨重复累积旋转 |
| [bench_quant](quant.cu) | 对应的 CPU 编码、scale 和还原结果逐项核对。含奇数 K、奇数组和全零组 | 权重量化单列。每次还原 W + cuBLAS 对比直接解码点积。DP4A 另测已量化输入和每次动态量化 X 两种边界 |
| [bench_mma](mma.cu) | X 和 W 均离线量化，每行一个 FP32 scale。INT8 或 E4M3 | 16×8×32 warp MMA 对比两侧反量化 + FP16 GEMM，INT8 另测 DP4A。FP8 需要 SM89+ 的编译映像和 CUDA 12.4+，在 A800 上明确跳过 |
| [bench_fp4_sm120a](fp4_sm120a.cu) | M、N、K 为 16、8、64 的倍数。两侧每 16 个 E2M1 共享 UE4M3，张量级系数固定为 1 | 预解码的 FP16 GEMM、每次解码两侧再 GEMM、原生块缩放 16×8×64 MMA，均写 FP32。排除 CPU 校准与打包 |
| [bench_decoder](decoder.cu) | 两层因果解码器，FP16、W8A16、W4A16、E4M3-A16、E2M1-A16。小形状为 B=2、S=6+1，大形状为 B=1、S=128+1 | 每种权重分别比较拆分、融合、融合 Graph 回放。包含 embedding 至全部 logits、KV 写入，不含分配、权重打包、采样及 Graph 建图 |

大形状用于对比路径，包含单 token、小批量和多 token 场景，规模受 CPU 全量验算成本限制。单步回放重复覆盖同一个缓存位置。每次首轮验证会污染工作区及待写 KV 切片以排除旧结果，保留前缀。CPU 独立重算整个序列，按 batch 和位置截取预期 logits。输入有限，稠密路径和量化路径均允许浮点舍入误差。容差在各 .cu 的 `check` 调用中声明。

## Attention 的计时边界与 Nsight 时间线

四种实现均从现成的 FP16 Q、K、V 算到 FP16 输出，按同一 CPU 参考和相同容差校验。完整解码器中的 Q/K/V 投影、RoPE、KV 缓存写入、输出投影和残差归一化见 [decoder.cu](../src/decoder/decoder.cu)，这些操作均在 attention 的计时范围外。

| NVTX 范围 | 一次调用的发射顺序 |
|---|---|
| `attention/materialized` | `scores_kernel` 计算缩放后的 QKᵀ 并应用掩码 → `softmax_kernel` 原地归一化 → `weighted_sum_kernel` 计算 PV |
| `attention/online` | `online_kernel` 用在线 softmax 累积输出。默认 S=1 且 L≥128 时每个块用 8 个 warp 拆分 KV |
| `attention/custom_gemm` | `custom_gemm/QK` → 仅多查询因果场景执行 `causal_mask_kernel` → `softmax_kernel` → `cast_probs_kernel` → `custom_gemm/PV` |
| `attention/cublas` | `cuBLAS/QK` → 仅多查询因果场景执行 `causal_mask_kernel` → `softmax_kernel` → `cast_probs_kernel` → `cuBLAS/PV` |
| `rope_kv/separate`、`rope_kv/fused` | 前者为 `rotate_kernel<false>` → `append_kernel`，后者为 `rotate_kernel<true>` |

### 自定义 GEMM 的开发入口

[GemmAttention](attention_gemm.cuh) 为 Custom GEMM 和 cuBLAS 共用同一套批指针表、因果掩码、FP32 softmax 和概率转换。两次矩阵乘法都用 FP16 输入和 FP32 累加。PV 前的 FP16 转换计入完整调用。拆分实现保留 FP32 概率。两种 GEMM 后端均可通过内层 NVTX 范围区分 QK 和 PV。

修改 [gemm.cu](../src/gemm/gemm.cu) 的 `gemm_tile` 可以同时改变 QK 和 PV。需要改变线程布局时，同步修改 `custom_gemm_kernel` 与 `custom_gemm` 中的网格配置。保留 [GemmBatch](../include/cuops/ops/gemm.h) 接口即可复用现有校验和计时。批指针表在 GPU 上，每个矩阵按行存储，行跨度以元素计。预填充时 M=S，每个查询头一组。单步解码时 M=H/KV，每个 KV 头一组，K/V 无需复制。

| 阶段 | A | B 的物理形状 | transpose_b | alpha | C |
|---|---|---|---|---|---|
| QK | Q[M,D] | K[L,D] | true | 1/√D | FP32 [M,L] |
| PV | P[M,L] | V[L,D] | false | 1 | FP16 [M,D] |

开发时用 `--check-only` 只做正确性校验，跳过预热、CUDA Event 计时和 CSV 输出。加 `--quick` 只校验小形状。下面使用 RTX 4060 的预设构建目录。

```sh
cmake --preset rtx4060
cmake --build build/rtx4060 --target bench_attention
build/rtx4060/benchmark/bench_attention --check-only
ctest --test-dir build/rtx4060 -R '^gpu_attention_gemm$' --output-on-failure
```

[GEMM 边界用例](../tests/attention_gemm.yaml) 单独覆盖分块尾部、矩形双向注意力、多 KV 头解码和单元素矩阵，不加入默认计时形状。

### 性能采集

用独立运行测完整调用，另做一次 Nsight Systems 采集。下面的命令假定已构建对应目标并将 nsys 加入 PATH。

```sh
bin=build/pro6000/benchmark/bench_attention
out=benchmark/results/attention
mkdir -p "$out"
for i in 1 2 3; do
    "$bin" --warmup 10 --repeats 50 --samples 21 > "$out/run$i.csv" 2> "$out/run$i.log" || exit 1
done
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite \
    -o "$out/attention" "$bin" --warmup 5 --repeats 10 --samples 3
python benchmark/attention_profile.py "$out/attention.sqlite" "$out"/run*.csv
```

[汇总脚本](attention_profile.py) 在 SQLite 所在目录生成三个文件。每组的 `attention_summary.csv` 记录多轮 CUDA Event 中位数的中位数及波动范围。`launches.csv` 按 GPU 起始时间列出每次发射的 correlation ID、stream、时间戳、启动配置和显存相关字段。`kernels.csv` 按形状、实现与内核配置汇总单次执行时长。脚本只取 `timed` 范围内提交的调用，排除校验和预热。各 kernel 在原调用序列中采样，单项中位数之和不包含发射间隙，不能替代完整调用的计时。

## 如何读 CSV

[bench.cuh](bench.cuh) 在同一非阻塞 stream 上使用 CUDA Event。一个样本是连续 repeats 次完整调用的总时长除以 repeats，单位为微秒。每组记录 min、median 和最近秩 P90。默认 warmup=5、repeats=20、samples=7，此时 P90 等于最大样本。quick 默认均为 1，只用于冒烟检查。主机和设备间的数据传输、CPU 校验、内存分配都在计时之外。

事件之间可能包含主机发射不足导致的空闲、cuBLAS 查询、MMA 可用性检查、CUTLASS 参数检查和初始化带来的提交间隔。测量目标是重复调用接口的设备时间区间。计时循环复用同一组缓冲区，可能受 L2 缓存影响。手写内核使用固定教学配置，未作按形状搜索。

```sh
bin=build/pro6000/benchmark
compute-sanitizer --tool memcheck "$bin/bench_decoder" --quick
compute-sanitizer --tool racecheck "$bin/bench_linear" --quick
nsys profile --trace=cuda,nvtx -o decoder "$bin/bench_decoder" --quick
ncu --set basic -k regex:projection "$bin/bench_linear" --quick
cuobjdump --list-elf "$bin/bench_mma"
cuobjdump --dump-sass "$bin/bench_fp4_sm120a"
```

先在 Systems 中找 `op/variant/shape` 下的 `warmup` 和 `timed` 范围。再在 Compute 中检查目标 kernel 的访存、占用率和指令。分析器运行与正式计时分开。将单次运行的 all.csv 载入[交互学习页](../docs/transformer.html)，选择同一算子和形状，再选择基线。

## 可以在 CPU 上复现的实验

```sh
cmake --preset cpu
cmake --build build/cpu --parallel 4
ctest --test-dir build/cpu --output-on-failure
build/cpu/benchmark/study_quant > /tmp/cuops-study.csv
```

[quant_study.cpp](quant_study.cpp) 使用种子 17 的随机两层模型、129 个 token 和 512 维输出。CPU 量化再还原权重，参考前向保留 FP32 中间张量。相对 L2 为 ‖logits_q − logits_dense‖₂ / ‖logits_dense‖₂。压缩倍数仅计算投影权重和 LM head，分母包含打包填充和 FP32 缩放值。

[本地记录](quant_study.csv) 中 G=32 的 INT4 编码占 180224 B，缩放占 45056 B，FP16 原始投影占 720896 B，得到 3.2 倍压缩。相对 L2 约 7.67%，129 个位置有 21 个 top-1 改变。权重分布是刻意构造的离散均匀分布，不能由此排列真实模型的量化质量。学习页内嵌同份 CSV，离线打开不需要 HTTP 服务。

## 参考与实现选择

- [CUTLASS Efficient GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html) 提供 CTA、warp、指令和 epilogue 的分层思路。可选对照直接实例化 [CUTLASS v4.2.1 的 device::Gemm](https://github.com/NVIDIA/cutlass/blob/v4.2.1/include/cutlass/gemm/device/gemm.h)，要求 N、K 可被 8 整除。
- [fuse 的注意力融合边界](https://github.com/CyberSecurityErial/fuse/blob/main/benchmarks/sm103/ATTENTION_FUSION.md) 帮助确定 RoPE 的位置、完整隐藏维归约与保留残差的要求。对应实现为单卡的 `rope_append_kv` 与 `add_rms_norm`。
- [PTX ISA 8.7](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html) 和 [CuTe 的 SM120 traits](https://github.com/NVIDIA/cutlass/blob/v4.2.1/include/cute/atom/mma_traits_sm120.hpp#L136-L163) 用于核对寄存器分配与缩放因子布局。通用 FP4 权重解码与原生 120a 块缩放路径的格式不同，不能直接交换缓存。

## 离线验证记录

2026-12-15 在本地 macOS 上运行了 CPU Release 测试和带 AddressSanitizer、UndefinedBehaviorSanitizer 的测试，均为 7/7 通过。另用本机临时 Linux arm64 环境进行离线构建，工具链为 CMake 3.31.6、GCC 12.2、nvcc 12.8.93。a800、pro6000 和 dual 分别编译、链接通过，CPU 测试各 7/7 通过。pro6000 与 dual 启用 CUTLASS 4.2.1，a800 使用默认无 CUTLASS 路径。未验证其他 CUDA 版本。

本地 `cuobjdump --list-elf` 显示 dual 的六个程序各有 SM80 与 SM120 映像，独立的 FP4 程序只有 SM120a 映像。用 `cuobjdump --dump-sass` 加 nvdisasm 读取以下助记符。

| 源程序 | 对应映像 | 观察到的机器指令 |
|---|---|---|
| linear | SM80 | `LDGSTS.E.BYPASS.128`、`HMMA.16816.F32` |
| mma | SM80 | `IMMA.16832.S8.S8` |
| mma | SM120 | `QMMA.16832.F32.E4M3.E4M3` |
| fp4_sm120a | SM120a | `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` |

没有 NVIDIA GPU 参与本次验证，尚无 GPU 数值对照、Compute Sanitizer、CUDA Graph 回放或真实延迟结果。离线反汇编不说明实际发射数量、硬件利用率或加速比。
