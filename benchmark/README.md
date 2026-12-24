# Transformer 实验说明

所有命令从仓库根目录执行。机器无需安装 Python 包。用 CMake 3.25+、C++17、NVIDIA nvcc 和包含 cuBLAS、NVTX3 头文件的 CUDA Toolkit。预设会把文件写入 `build/<预设名>/`。

| 预设 | CUDA 目标 | 说明 |
|---|---|---|
| cpu | 无 | C++ 对照测试和量化实验 |
| a800 | 80 | CUDA 12.0+，不发射原生 FP8/FP4 MMA |
| rtx4060 | 89 | CUDA 12.0+，FP8 MMA 需要 CUDA 12.4+ |
| pro6000 | 120 | CUDA 12.8+，另生成独立的 120a FP4 可执行文件 |
| dual | 80 和 120 | CUDA 12.8+，默认仅包含两卡均可启动的程序 |

## 复现

```sh
# 确认设备与工具链
nvidia-smi
nvcc --version

# 在目标卡上选择对应的一行。先跑 quick，再测完整形状
CUDA_VISIBLE_DEVICES=0 benchmark/run.sh pro6000 --quick
CUDA_VISIBLE_DEVICES=0 benchmark/run.sh pro6000 --warmup 10 --repeats 50 --samples 21
CUDA_VISIBLE_DEVICES=0 benchmark/run.sh rtx4060 --warmup 10 --repeats 50 --samples 21
CUDA_VISIBLE_DEVICES=0 benchmark/run.sh a800 --warmup 10 --repeats 50 --samples 21

# 已有本地 CUTLASS checkout 时，加入一个 Sm80 TensorOp 对照
CUTLASS_ROOT=/path/to/cutlass JOBS=2 benchmark/run.sh dual --quick
```

脚本串行执行各套实验，记录 Git 状态、GPU、CUDA 和 CMake 信息。数值校验结果、跳过原因和误差写入各自的 .log。一个套件失败会返回非零，失败的输出保留为 .part。全部成功才生成 all.csv。建议同一块空闲卡上重复三遍，分开保存并检查波动。不要将不同设备或不同精度的比值当成一次融合的收益。

每次运行会备份设备、通用内核、运行时 YAML 和实际生成的 `kernels.hpp`，传入 `--config` 时也保存覆盖文件。详见[设备与内核配置](../README.md#设备与内核配置)。仅调试一个算子时可直接构建并运行对应目标。

```sh
cmake --preset pro6000
cmake --build build/pro6000 --parallel 2
ctest --test-dir build/pro6000 -L gpu --output-on-failure
build/pro6000/benchmark/bench_attention --quick --check-only --config tests/attention_gemm.yaml
build/pro6000/benchmark/bench_decoder --quick
build/pro6000/benchmark/bench_quant --samples 21 > quant.csv
```

## 对照实验

当前 `bench_attention` 还会比较独立 Warp 与 Block Online Softmax，测试自定义 GEMM 和 cuBLAS，并在 KV 长度为 128、256、2048、4096 时测试融合掩码、Softmax 和类型转换。单 token 时增加 GQA Flash-Decoding，多段时另测单段对照。`bench_decoder` 单步增加 `gqa_flash` 和 `gqa_flash_graph`。

| 程序 | 控制变量与输入 | 计时边界 |
|---|---|---|
| [bench_linear](linear.cu) | 同一 X[M,K]、W[N,K]，单独按输入精度建立 CPU 参考 | cuBLAS、WMMA 标量与异步、可选 CUTLASS。Q:K:V = 4:1:1 的打包投影与 3 次 GEMM 都输出相同行跨度。Bias + tanh GELU 对比包含完整投影 |
| [bench_pointwise](pointwise.cu) | 检查残差值和归一化输出，含奇数列和并列最大值 | Add + RMS、SiLU + 乘法分别对比 2 次和 1 次发射。另测 LayerNorm、embedding、greedy |
| [bench_attention](attention.cu) | [B,S,H,D]，KV 步长按容量计算，含双向 MHA、分段 GQA、单步 MQA、D=13/48/65/256 | 物化分数 + softmax + PV 对比在线 attention。RoPE + 缓存写入独立对照，输入不跨重复累积旋转 |
| [bench_quant](quant.cu) | 对应的 CPU 编码、scale 和还原结果逐项核对。含奇数 K、奇数组和全零组 | 权重量化单列。每次还原 W + cuBLAS 对比直接解码点积。DP4A 另测已量化输入和每次动态量化 X 两种边界 |
| [bench_mma](mma.cu) | X 和 W 均离线量化，每行一个 FP32 scale。INT8 或 E4M3 | 16×8×32 warp MMA 对比两侧反量化 + FP16 GEMM，INT8 另测 DP4A。FP8 需要 SM89+ 的编译映像和 CUDA 12.4+，在 A800 上明确跳过 |
| [bench_fp4_sm120a](fp4_sm120a.cu) | M、N、K 为 16、8、64 的倍数。两侧每 16 个 E2M1 共享 UE4M3，张量级系数固定为 1 | 预解码的 FP16 GEMM、每次解码两侧再 GEMM、原生块缩放 16×8×64 MMA，均写 FP32。排除 CPU 校准与打包 |
| [bench_decoder](decoder.cu) | 两层因果解码器，FP16、W8A16、W4A16、E4M3-A16、E2M1-A16。小形状为 B=2、S=6+1，大形状为 B=1、S=128+1 | 每种权重分别比较拆分、融合、融合 Graph 回放。包含 embedding 至全部 logits、KV 写入，不含分配、权重打包、采样及 Graph 建图 |

大形状用于对比路径，包含单 token、小批量和多 token 场景，规模受 CPU 全量验算成本限制。单步回放重复覆盖同一个缓存位置。每次首轮验证会污染工作区及待写 KV 切片以排除旧结果，保留前缀。CPU 独立重算整个序列，按 batch 和位置截取预期 logits。输入有限，稠密路径和量化路径均允许浮点舍入误差。容差在各 .cu 的 `check` 调用中声明。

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

以上仅为离线构建与反汇编结果，无法据此判断实际发射数量或硬件利用率。

## PRO 6000 实测记录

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

同日较早的测试使用驱动 580.82.09，每轮 CPU 7/7 通过、GPU 数值检查 340 项通过，7 个程序的 memcheck 均为 0 个错误。[旧版计时表](../docs/asset/pro6000/three_run_stats.csv) 包含 252 组配置，其中 61 组轮间极差超过中位数的 5%。[旧版时间线](../docs/asset/attention/pipeline.svg)和[逐次发射数据](../docs/asset/attention/trace.csv)仅对比分步与 Online，未包含新增的融合 GEMM 和 GQA Flash-Decoding。
