# Jetson Orin NX 16 GB 上的 Qwen4 EdgeMoE

此分支支持 Qwen4-35B-A3B-Q4_K_M 的单流文本推理。运行入口从标准输入读取一行原始提示，执行贪心续写。上下文预算为 4096 token，包含输入和生成。MTP 关闭。Qwen3.5 可以通过同仓库的 `scripts/run-edge-moe-qwen35.sh` 启动。

## 在现有 Jetson 上运行

```bash
cd EdgeMoE
printf '%s\n' 'The capital of France is' | ./scripts/run-edge-moe-qwen4.sh 16
```

参数是最大生成 token 数，范围为 1 到 128。进入交互模式时，可以直接运行脚本，等终端出现 `Mode=V4 native CUDA FFN` 再输入一行文本。标准输出包含生成结果、prefill 和 decode 耗时，以及分阶段的 LES 和 SSD 预取计数。prefill 从开始处理输入计时，启动时的模型加载和专家预热单独计时。

## 存储与调度

| 数据 | 位置和读取方式 |
| --- | --- |
| 40 个主干层的路由专家 | 每层 256 个，每 token 选 8 个。gate、up、down 三块 Q4_K 权重按专家连续排列于 Qwen4 专属的 16.875 GiB SSD pack 中。真实路由和 LES 共用已有 slot 缓存与完成事件。 |
| n-gram 嵌入表 | 保留在原 GGUF 的 `per_layer_token_embd.weight` 中。模型在第 2 层使用该表，每个 token 从二元和三元哈希各得到 8 个行号。驱动显式开启 lazy 映射，CPU 从 Q5_0 表取所需行，再交给后续投影。Linux 可以按页缓存已访问区域。 |
| 注意力和残差 | 保留 Qwen4 的 GDN、QSA 稀疏注意力和四路门控残差。在每层实际 FFN 输入上同时构建真实路由与下一层的预测路由。真实路由决定参与 FFN 的专家，LES 只决定可能提前读取哪些权重。 |
| 专家预热 | 使用 Qwen4 单独标定的 3840 个专家（每层 96 个），来自三条技术问答、算法及摘要提示。换工作负载时可以重新标定。预热只读专家 pack，n-gram 继续按需访问。 |

专家池设置为 8192 MiB，实际提供 4854 个 slot，其中 64 个预留给推测读取。保留 128-token prefill 微批、首批缺失专家分四组、就绪专家优先、各波直接写回，以及单 token decode 融合内核。LES 的候选数为 8，prefill / decode 预取预算分别为 8 / 1。

## 从源码构建和准备权重

在已安装 CUDA 的 Jetson 上，从仓库的上一级目录执行以下命令。

```bash
cd EdgeMoE
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=OFF -DGGML_BACKEND_DL=OFF -DEDGE_MOE_V3=ON
cmake --build build --target edge-moe-qwen4 edge-moe-pack -j4
```

现有板端 pack 已生成并完整验证。如在新机器上部署，先将同一份 GGUF 放入模型目录，再生成并逐字节校验 pack。

```bash
dir="$HOME/models/Qwen4-35B-A3B-Q4-GGUF"
model="$dir/Qwen4-35B-A3B-Q4_K_M.gguf"
pack="$dir/Qwen4-35B-A3B-Q4_K_M.experts.pack"
./build/bin/edge-moe-pack create "$model" "$pack"
./build/bin/edge-moe-pack verify "$model" "$pack"
```

当前 pack 的 SHA-256 为 `8940c0176db820507253f2a232a33683d3e1e0bb740c27de4dd119b3990f3b5e`。使用 `QWEN4_MODEL_DIR` 可指定其他目录。

## 更换专家预热清单

默认清单为 `runtime/llama.cpp/src/edge-moe/qwen4-preload.txt`。`QWEN4_PRELOAD_FILE=/path/to/manifest` 使用指定清单，`QWEN4_PRELOAD_FILE=''` 可冷启动。以下示例假设每个 `prompt-*.txt` 各有一行代表性提示，至少包含两个 token。每份日志来自一个单独的进程。

```bash
for input in prompt-*.txt; do
  QWEN4_PRELOAD_FILE='' EDGE_MOE_CALIBRATE_FIRST_BATCH=1 \
    ./scripts/run-edge-moe-qwen4.sh 1 < "$input" 2> "$input.cal.log"
done
python3 scripts/edge-moe-preload-manifest.py --per-layer 96 \
  --output my-qwen4-preload.txt prompt-*.txt.cal.log
```

标定仅统计每条提示首个微批的真实路由。清单先按跨提示覆盖数排序，再按实际命中数排序。读入清单的专家数量必须能放入常规 slot 池。

## 板端验收

- 5、129、2055-token 输入分别覆盖短提示、128+1 的微批边界、2048-token 稀疏注意力门槛。与同一 GGUF 的独立 Mac CPU 路径对照，19 个所查位置的 top-1 全部一致。在 Jetson 上直接读取第 4 层（索引 3）的 QSA 掩码，2055 个历史位置中最后一个查询保留 2051 个，排除一个完整的 4-token 池。2055-token 输入按贪心续写得到 `indigo compass`。稀疏位置的全词表 logits 仍有差异，2055 处的中心化余弦为 0.844，前十候选重合 4 个。
- 在同一台 Jetson 上，用标准 llama.cpp 路由专家路径、1 GiB 原生专家缓存以及相同微批和输入再做对照。短提示、129 和 2055 token 三组共比较 34 行完整 logits，34 行 top-1 一致。2055 位置两条板端路径的中心化余弦为 0.956，同位置标准板端路径与 Mac CPU 的中心化余弦为 0.834。
- 129-token 输入的 Linux 页表采样显示，13.11 GiB 的 n-gram 表在模型就绪时有 0 个驻留页，prefill 后有 428 个 4 KiB 页（1.67 MiB）。这是进程页表中实际驻留的文件页，磁盘读取量还受系统页缓存影响。
- 以默认清单独立运行 129-token 提示，prefill 2.104 秒，贪心生成 32 个 token，31 个 decode 步平均 11.72 tok/s。专家预热额外用时 2.645 秒。这是单次测量。该次 prefill 完成 346 次 LES 预取，其中 282 次在实际需求前就绪并命中。
