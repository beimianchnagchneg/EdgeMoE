#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'Usage: run-edge-moe-qwen35.sh [new_tokens=16] < one-line-prompt.txt'
    exit 0
fi
count=${1:-16}
if (( $# > 1 )) || [[ ! $count =~ ^[1-9][0-9]{0,2}$ ]] || (( count > 128 )); then
    echo 'Expected a generated token count in 1..128.' >&2
    exit 2
fi
dir=${QWEN35_MODEL_DIR:-$HOME/models}
model=$dir/Qwen3.5-35B-A3B-Q4_K_M.gguf
export EDGE_MOE_PACK="$dir/Qwen3.5-35B-A3B-Q4_K_M.experts.pack"
if [[ ! -r $model || ! -r $EDGE_MOE_PACK ]]; then
    echo "Missing Qwen3.5 GGUF or verified expert pack in $dir" >&2
    exit 1
fi
export EDGE_MOE=1 EDGE_MOE_V4=1 EDGE_MOE_IO=direct EDGE_MOE_QD=4 EDGE_MOE_LES_K=8
export EDGE_MOE_PREFETCH_WORKER=1 EDGE_MOE_PREFETCH_BUDGET=1 EDGE_MOE_SPEC_SLOTS=64 EDGE_MOE_V10=0
export GGML_CUDA_DISABLE_FUSION=1 EDGE_MOE_V11=1 EDGE_MOE_V11_WARPS=4 EDGE_MOE_V111=1
export EDGE_MOE_V12_BATCH=128 EDGE_MOE_V12_KERNEL=2
export EDGE_MOE_CACHE_MIB=8192
export EDGE_MOE_PREFILL_BUDGET=8 EDGE_MOE_DECODE_BUDGET=1 EDGE_MOE_PREFILL_RETAIN=1
export EDGE_MOE_PRELOAD_FILE="$repo/runtime/llama.cpp/src/edge-moe/qwen35-preload.txt"
export EDGE_MOE_READY_FIRST=1 EDGE_MOE_READY_FIRST_MIN_TOKENS=128
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset EDGE_MOE_DOWN_N8
bin=$repo/build/bin
export LD_LIBRARY_PATH="$bin:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec stdbuf -oL "$bin/edge-moe-qwen35" "$model" "$EDGE_MOE_CACHE_MIB" "$count"
