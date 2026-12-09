# EdgeMoE

[简体中文](README.md) · **English**

EdgeMoE runs Qwen3.5-35B-A3B and Qwen4-35B-A3B on the **Jetson Orin NX SUPER 16 GB**. It keeps routed expert weights on an NVMe SSD, reads selected experts into an 8 GiB cache, and runs the expert FFN on the GPU. With a 128-token prompt in 40 W mode, Qwen3.5 measured **2.197 s** to first token and **13.74 tok/s** in single-stream decode. Qwen4 measured **1.939 s** and **11.75 tok/s**.

`main` provides both model launchers. `qwen3.5-final` contains the dedicated Qwen3.5 release, and `edge-moe-qwen4` contains the Qwen4 adaptation.

## Run on Jetson

Install the CUDA Toolkit for your Jetson Linux release. Run the commands below from the repository root. Compute capability `87` targets Orin. Check the compiler path with `/usr/local/cuda/bin/nvcc --version`.

```bash
sudo apt-get install build-essential cmake ninja-build liburing-dev

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=87 -DGGML_CUDA=ON \
  -DGGML_CUDA_GRAPHS=OFF -DGGML_BACKEND_DL=OFF -DEDGE_MOE_V3=ON
cmake --build build --target edge-moe-pack edge-moe-qwen35 edge-moe-qwen4 -j4
```

Place the **Q4_K_M GGUF** on a local SSD that supports direct I/O.

| Model | Default directory | GGUF filename | Directory override |
|---|---|---|---|
| Qwen3.5 | `~/models` | `Qwen3.5-35B-A3B-Q4_K_M.gguf` | `QWEN35_MODEL_DIR` |
| Qwen4 | `~/models/Qwen4-35B-A3B-Q4-GGUF` | `Qwen4-35B-A3B-Q4_K_M.gguf` | `QWEN4_MODEL_DIR` |

Create the expert pack once from the model’s GGUF, allowing another **16.875 GiB** on the SSD. `verify` compares every expert in all 40 layers byte for byte against the GGUF. For Qwen4, set `model` to the Qwen4 file in the table.

```bash
model="${QWEN35_MODEL_DIR:-$HOME/models}/Qwen3.5-35B-A3B-Q4_K_M.gguf"
pack="${model%.gguf}.experts.pack"
./build/bin/edge-moe-pack create "$model" "$pack"
./build/bin/edge-moe-pack verify "$model" "$pack"
```

Run the launcher for your model. The final argument sets the maximum number of generated tokens (1–128).

```bash
printf '%s\n' 'The capital of France is' | ./scripts/run-edge-moe-qwen35.sh 16
printf '%s\n' 'The capital of France is' | ./scripts/run-edge-moe-qwen4.sh 16
```

For an interactive prompt, run the same script and type one line when `Mode=V4 native CUDA FFN` appears. Input and output share a 4096-token context. The driver prints the completion, prefill and decode timings, expert cache hits, SSD bytes read, and prefetch statistics.

## How the engine runs experts

1. **Expert packing and caching.** The pack stores each expert’s Q4_K gate, up, and down matrices contiguously. The cache holds 4854 expert slots, including 64 reserved for speculative reads. At startup the driver reads 3840 experts selected from a model-specific warmup manifest.
2. **Look-ahead expert scheduling (LES).** Each layer routes each token to 8 of 256 experts. The scheduler also feeds the current FFN input into the next layer’s router. A background worker prefetches predicted experts through `io_uring`, skipping resident weights. The next layer’s actual router selects the experts to compute and triggers demand reads for any misses. The prefill and decode prefetch budgets are 8 and 1 respectively, with an I/O queue depth of 4.
3. **Prefill.** In microbatches of up to 128 tokens, CUDA kernels group tokens by expert for the gate, up, and down projections. In the first full microbatch, resident experts run immediately. Missing experts are read in four groups and run as each group becomes ready. Each group writes directly to its routed output positions before the weighted top-8 reduction. The kernels optimize Q4_K header reads, shared-memory row stride, and weight transfers.
4. **Decode.** A single-token CUDA kernel fuses weight unpacking with matrix-vector multiply-accumulate. Decode reuses experts cached during prefill and keeps each slot pinned until the GPU finishes using its weights.
5. **Qwen4 n-gram embeddings.** The driver memory-maps the 13.11 GiB Q5_0 table from the GGUF. Each token selects eight bigram rows and eight trigram rows. In a 129-token run, the process had zero resident pages in that mapping at startup and 428 resident 4 KiB pages (1.67 MiB) after prefill. The graph retains the model’s four-way gated residual and sparse attention.

## Single-stream performance

Medians measured on a Jetson Orin NX SUPER 16 GB in 40 W mode with a Predator GM7 NVMe SSD, using the same two English prompts.

| Model | Input tokens | Prefill (s) | TTFT (s) | Decode (tok/s) | Startup expert warmup (s) |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-35B-A3B | 128 | 2.195 | 2.197 | 13.74 | 2.715 |
| Qwen4-35B-A3B | 128 | 1.938 | 1.939 | 11.75 | 2.678 |
| Qwen3.5-35B-A3B | 530 | 4.847 | 4.851 | 12.94 | 2.702 |
| Qwen4-35B-A3B | 530 | 4.696 | 4.701 | 11.73 | 2.690 |

Four fresh processes per input measured warmup, prefill, and time to first token (TTFT). TTFT starts when the prompt is submitted after warmup and ends at the first output token. Three further runs each generated 128 tokens greedily. Decode throughput counts the 127 intervals between the first and last visible tokens.

## Source guide

| Location | Contents |
|---|---|
| [Launch scripts](scripts) | Model-specific entry points |
| [EdgeMoE runtime](runtime/llama.cpp/src/edge-moe) | Expert pack format, direct I/O, slot cache, prefetch, grouped scheduling, and text drivers |
| [Graph integration](runtime/llama.cpp/src/llama-graph.cpp) | Actual routing, next-layer predictions, and expert FFN nodes |
| [CUDA kernels](runtime/llama.cpp/ggml/src/ggml-cuda) | Grouped prefill and W4A16 decode |
| [Qwen4 adaptation notes (Chinese)](docs/edge-moe-qwen4.md) | n-gram loading, expert warmup calibration, and on-device validation |

## Upstream and licenses

EdgeMoE builds on llama.cpp. Model weights are distributed under their respective publishers’ licenses. Generate the expert pack locally from those weights. [Upstream revision](https://github.com/ggml-org/llama.cpp/commit/e6443bd7eb970d940b0669cd9ea0d82d91d620a1) · [llama.cpp README](runtime/llama.cpp/README.md) · [MIT license](LICENSE) · [Third-party licenses](runtime/llama.cpp/licenses)
