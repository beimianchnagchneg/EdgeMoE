# EdgeMoE

**简体中文** · [English](README.en.md)

EdgeMoE 基于 llama.cpp，在 **Jetson Orin NX SUPER 16 GB** 上运行 Qwen3.5-35B-A3B 和 Qwen4-35B-A3B。模型的路由专家权重放在 NVMe SSD 上，运行时按需读入 8 GiB 专家缓存，由 GPU 执行 FFN。在 40 W 模式下，128 token 输入的板端实测中，Qwen3.5 的首 token 耗时为 **2.197 秒**，单流解码为 **13.74 tok/s**。Qwen4 分别为 **1.939 秒**和 **11.75 tok/s**。

`main` 提供两个模型的入口，`qwen3.5-final` 保存 Qwen3.5 专用版本，`edge-moe-qwen4` 标记本次 Qwen4 适配版本。

## 在 Jetson 上运行

在 Jetson 的 Linux 环境中安装与系统匹配的 CUDA Toolkit，以及 C/C++ 编译器、CMake、Ninja 和 liburing 开发包。以下命令在仓库根目录执行，目标架构 `87` 对应 Orin。可用 `/usr/local/cuda/bin/nvcc --version` 确认 CUDA 编译器路径。

```bash
sudo apt-get install build-essential cmake ninja-build liburing-dev

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=87 -DGGML_CUDA=ON \
  -DGGML_CUDA_GRAPHS=OFF -DGGML_BACKEND_DL=OFF -DEDGE_MOE_V3=ON
cmake --build build --target edge-moe-pack edge-moe-qwen35 edge-moe-qwen4 -j4
```

准备所选模型的 **Q4_K_M GGUF**，存放在支持直接 I/O 的本地 SSD 上。两个启动脚本分别使用以下文件。

| 模型 | 默认目录 | GGUF 文件名 | 自定义目录 |
|---|---|---|---|
| Qwen3.5 | `~/models` | `Qwen3.5-35B-A3B-Q4_K_M.gguf` | `QWEN35_MODEL_DIR` |
| Qwen4 | `~/models/Qwen4-35B-A3B-Q4-GGUF` | `Qwen4-35B-A3B-Q4_K_M.gguf` | `QWEN4_MODEL_DIR` |

首次使用某个模型时，从它自己的 GGUF 生成专家 pack。每个模型需要额外 **16.875 GiB** 的 SSD 空间保存 pack。以下以 Qwen3.5 为例，Qwen4 使用表中的对应路径和文件名。

```bash
model="${QWEN35_MODEL_DIR:-$HOME/models}/Qwen3.5-35B-A3B-Q4_K_M.gguf"
pack="${model%.gguf}.experts.pack"
./build/bin/edge-moe-pack create "$model" "$pack"
./build/bin/edge-moe-pack verify "$model" "$pack"
```

`verify` 读取全部 40 层的专家权重，与源 GGUF 逐字节比对。准备好对应 pack 后，任选一条命令执行单流贪心续写。

```bash
printf '%s\n' 'The capital of France is' | ./scripts/run-edge-moe-qwen35.sh 16
printf '%s\n' 'The capital of France is' | ./scripts/run-edge-moe-qwen4.sh 16
```

末尾数字为最多生成的 token 数，范围 1–128。也可以直接运行脚本，等到终端显示 `Mode=V4 native CUDA FFN` 后输入一行提示。总上下文容量为 4096 token。每个进程会输出生成文本、阶段耗时、专家缓存命中数、实际读盘量和 LES 预取统计。

## 专家从 SSD 到 GPU 的路径

1. **权重重排。** 打包工具按层、按专家重新排列 GGUF 的 gate、up 和 down 投影，使同一专家的三个 Q4_K 矩阵连续存储。8 GiB 缓存可容纳 4854 个 slot，每个 slot 放一个完整专家的三个矩阵，其中 64 个 slot 留给推测预取。每个模型有独立的预热清单，启动时预读 3840 个专家。
2. **前瞻专家调度（LES）。** 每层有 256 个路由专家，每个 token 实际选择 8 个。运行本层时，调度器还将本层 FFN 的输入交给下一层的路由器，预测下一层可能使用的专家。过滤已驻留的专家后，后台线程通过 `io_uring` 向 SSD 提交预取。下一层的真实路由决定参与计算的专家，预测失误时按需补读。默认 prefill / decode 预取预算为 8 / 1，队列深度为 4。
3. **Prefill 批量计算。** 每个微批最多 128 个 token。GPU 将分给同一专家的 token 组合起来计算 gate、up 和 down。首个满微批先算已就绪的专家，将缺失专家分四组读取，每组就绪后即可计算。各组把结果写回对应的路由位置，最后按原来的 Top-8 权重求和。分组 CUDA 内核针对 Q4_K 块头读取、共享内存行距和权重搬运作了优化。
4. **Decode 单 token 计算。** 单 token 路径复用 prefill 留下的专家缓存。自定义 CUDA 内核边解包量化块边做矩阵向量乘加，避免为每个专家生成一份完整的 FP16 权重副本。正在执行的专家占用的 slot 会保留到 GPU 完成使用。
5. **Qwen4 的 n-gram 表。** 驱动将 GGUF 中的 13.11 GiB Q5_0 嵌入表映射到 CPU 地址空间。每个 token 根据二元和三元哈希各查询 8 行，再将结果用于后续投影。一次 129-token 测试中，模型就绪时该映射驻留 0 页，prefill 后驻留 428 个 4 KiB 页（1.67 MiB）。Qwen4 的四路门控残差与稀疏注意力沿用模型本身的计算图。

## 单流性能

在同一台 Jetson Orin NX SUPER 16 GB（40 W、Predator GM7 NVMe）上，用相同的两份英语提示交替测量。表中为各组中位数。

| 模型 | 输入 token | Prefill（s） | TTFT（s） | 单流 decode（tok/s） | 启动时专家预热（s） |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-35B-A3B | 128 | 2.195 | 2.197 | 13.74 | 2.715 |
| Qwen4-35B-A3B | 128 | 1.938 | 1.939 | 11.75 | 2.678 |
| Qwen3.5-35B-A3B | 530 | 4.847 | 4.851 | 12.94 | 2.702 |
| Qwen4-35B-A3B | 530 | 4.696 | 4.701 | 11.73 | 2.690 |

每组用 4 个独立进程测首 token 时延和预热时间。TTFT 从专家预热完成、板端提交提示起，计到输出第一个 token。另用 3 个独立进程各生成 128 个 token，按首末输出间的 127 个间隔计算单流吞吐。两模型各自执行真实贪心生成，SSD 和专家缓存命中率会影响结果。

## 源码导航

| 路径 | 内容 |
|---|---|
| [scripts](scripts) | EdgeMoE 启动入口 |
| [src/edge-moe](runtime/llama.cpp/src/edge-moe) | 专家文件格式、直接 I/O、缓存和 slot 管理、前瞻预取、分组调度及文本驱动 |
| [src/llama-graph.cpp](runtime/llama.cpp/src/llama-graph.cpp) | 将真实路由、下一层的预测路由及专家 FFN 接入 ggml 图 |
| [ggml/src/ggml-cuda](runtime/llama.cpp/ggml/src/ggml-cuda) | 分组 prefill 与 W4A16 decode 的 CUDA 内核 |
| [docs/edge-moe-qwen4.md](docs/edge-moe-qwen4.md) | Qwen4 的 n-gram 加载、专家预热标定与板端验证 |

## 上游与许可

项目基于 [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/commit/e6443bd7eb970d940b0669cd9ea0d82d91d620a1)。上游使用说明见 [llama.cpp README](runtime/llama.cpp/README.md)。仓库保留上游的 [MIT 许可证](LICENSE) 和[第三方许可文件](runtime/llama.cpp/licenses)。模型权重由使用者按各模型发布方的许可另行获取，专家 pack 由对应权重在本地生成。
