# cuOps

以 C++17 和 CUDA 学习 Transformer 推理算子。目标平台为 NVIDIA A800（SM80）、GeForce RTX 4060（SM89）和 RTX PRO 6000 Blackwell（SM120）。

## 本地运行

CPU 对照测试与量化误差实验使用 CMake 3.25+ 和 C++17，无需 CUDA 或 Python。所有预设都使用 yaml-cpp 0.8，CMake 优先查找本地安装，缺少时首次配置会下载依赖。离线构建可指定 `-DFETCHCONTENT_SOURCE_DIR_YAML-CPP=/path/to/yaml-cpp`。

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

去掉 `--quick` 可跑完整形状。结果保存在 `benchmark/results/<本次目录>/all.csv`，可在学习页末尾本地打开。GPU 数值、运行速度和 Nsight 指标需要真机测量。仓库内的 [quant_study.csv](benchmark/quant_study.csv) 是 CPU 合成模型的量化误差实验。

## YAML 配置

| 文件 | 设置 | 生效时间 |
|---|---|---|
| [setting/device/](setting/device/) | 单卡架构、最低 CUDA 版本，可覆盖通用内核参数 | CMake 配置及构建 |
| [setting/kernels.yaml](setting/kernels.yaml) | 线程块大小、自定义批量 GEMM 的分块边长、MMA 和 Attention 的 warp 数、拆分 KV 的长度阈值 | 重新构建 |
| [setting/runtime.yaml](setting/runtime.yaml) | Conv1D 和 ReLU 的长度、线程数及重复次数，各套基准的计时和形状、解码器模型、量化分组 | 下次启动 |

以 RTX 4060 为例，在有 nvcc、Ninja 及 C++ 编译器的终端执行。Windows 可使用 VS x64 开发者命令行。

```sh
cmake --preset rtx4060 -G Ninja
cmake --build build/rtx4060 --parallel 4
ctest --test-dir build/rtx4060 --output-on-failure
```

设备配置已从 `setting/conv/` 移至 `setting/device/`。旧构建目录若缓存了原路径或架构，可用 `cmake --fresh --preset rtx4060 -G Ninja` 重新配置。单卡预设读取对应的设备文件，显式指定的 `CMAKE_CUDA_ARCHITECTURES` 或 `CUDAARCHS` 优先。`dual` 仍生成 SM80 和 SM120 两套映像。可通过 `-DCUOPS_DEVICE_CONFIG=路径` 指定设备文件，或通过 `-DCUOPS_RUNTIME_CONFIG=路径` 指定完整运行时配置。构建期 YAML 仅支持顶层数字键值。CMake 生成 `generated/cuops/kernels.hpp`，保留 WMMA 分块、指令布局等算法约束。

运行时可写一个只包含改动项的 `local.yaml`。映射逐项覆盖，列表整体替换。

```yaml
conv1d: {length: 513, threads: 128, repeats: 2}
quick_benchmark: {warmup: 2, samples: 3}
quick:
  linear: [[2, 35, 42]]
```

```sh
build/rtx4060/conv1d --config local.yaml
build/rtx4060/benchmark/bench_linear --quick --config local.yaml --repeats 4
build/rtx4060/benchmark/study_quant --config local.yaml
```

`--quick` 仅运行 `quick` 形状并使用 `quick_benchmark` 计时。常规模式按顺序运行 `quick` 和 `extra`，统一使用 `benchmark` 计时。命令行计时参数优先级最高。CPU 量化实验使用 `extra.decoder` 和 `study_groups`。设备文件可选的 `conv1d_threads_per_block` 和 `relu_threads_per_block` 会覆盖默认线程数，`--config` 可再覆盖它们。程序启动时读取 YAML，请保持配置文件可访问。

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
| [quant.cu](src/quant/quant.cu) | 逐行分组 INT8/INT4/E4M3/E2M1，融合解码点积、W8A8 DP4A |
| [mma.cu](src/gemm/mma.cu) · [fp4_sm120a.cu](src/quant/fp4_sm120a.cu) | 显式 warp 级 INT8、FP8 MMA 和 SM120a 原生块缩放 FP4 |
| [benchmark/](benchmark/) · [tests/](tests/) | 可选 CUTLASS 基线、CUDA Graph、分离与融合对照、CPU 参考和边界测试 |


