# cuOps

以 C++17 和 CUDA 学习 Transformer 推理算子。目标平台为 NVIDIA A800（SM80）和 RTX PRO 6000 Blackwell（SM120）。从[交互学习页](docs/transformer.html)开始，直接用浏览器打开本地 HTML 即可。源码入口为 [decoder.cu](src/decoder/decoder.cu)，形状、对照组和计时说明见 [benchmark/README.md](benchmark/README.md)。

## 在本地运行

CMake 3.25+ 和 C++17 即可运行 CPU 对照测试与量化误差实验，无需 CUDA 或 Python。

```sh
cmake --preset cpu
cmake --build build/cpu --parallel 4
ctest --test-dir build/cpu --output-on-failure
build/cpu/benchmark/study_quant
```

在装有 CUDA Toolkit 和匹配驱动的 Linux 目标机上，按卡选择一个命令。脚本会构建、运行 CPU 测试并依次执行带数值检查的 CUDA 实验。

```sh
benchmark/run.sh a800 --quick
benchmark/run.sh pro6000 --quick
```

去掉 `--quick` 可跑完整形状。结果保存在 `benchmark/results/<本次目录>/all.csv`，可在学习页末尾本地打开。GPU 数值、运行速度和 Nsight 指标需要真机测量。仓库内的 [quant_study.csv](benchmark/quant_study.csv) 是 CPU 合成模型的量化误差实验。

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

## 接入自己的权重

`cuops::tf::DeviceModel` 保存借用的设备指针，所有矩阵为连续行主序 [输出维, 输入维]。投影可逐个选择 FP16 或已打包的权重和缩放值。按 [benchmark/decoder.cu](benchmark/decoder.cu) 中的 Storage 示例构造投影，给每条并发序列独立分配 KV 和工作区。同一批中的样本共用前缀长度。

- 先调用 `config.validate(seq, offset)`。准备 `cache_size()` 个 half 和 `workspace_size(max_seq)` 个 half，后者按单次最大输入长度分配。
- 输入 `ids[B,S]` 为 int。输出 `logits[B,S,V]` 为 half。首次 offset 为 0，随后累加各次实际写入长度。复用缓存时保持 B、层数、容量、KV 布局与权重一致。
- 传入同一 CUDA stream 和 cuBLAS handle，使用主机标量模式。串行使用 handle，保持指针在设备完成前有效。需要逐步对照时另传 `B*S*heads*(offset+S)` 个 float 的 scores 空间。
- 默认路径用 cuBLAS 或逐组解码做投影。手写 WMMA、原生低精度 MMA、打包 QKV 和 CUTLASS 是独立对照。整模型不自动选择这些内核。

当前覆盖单卡 decoder-only Transformer 推理前向，使用连续 FP16 KV 缓存与合成权重。没有训练反向、编码器与解码器整网组合、模型文件加载器、跨卡通信或服务调度器。

原来的 [ReLU](src/relu/relu.cu) 和 [Conv1D](src/conv/conv1d.cu) 仍可通过常规 CMake 配置构建。实验预设关闭 YAML 及依赖它的 Conv1D，避免下载依赖。常规配置默认使用 `setting/conv/sm120.yaml`，可用 `CUOPS_DEVICE_CONFIG` 改为 SM80 配置。只构建原有示例时设置 `-DCUOPS_BUILD_TRANSFORMER=OFF`。
