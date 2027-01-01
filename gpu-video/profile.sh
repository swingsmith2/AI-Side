#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/gpu-video/results"
mkdir -p "$OUT"

export PATH="$HOME/.local/cuda-13.4/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.local/cuda-13.4/lib64:$ROOT/llama.cpp/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

echo "===== prepare tokens ====="
"$ROOT/cuda-infer/build/llama_ref" \
  "$ROOT/models/qwen2.5-0.5b-instruct-q4_0-local.gguf" \
  "KV cache stores keys and values." \
  8 \
  /tmp/cuda-infer-tokens.txt \
  /tmp/cuda-infer-llama-logits.bin \
  > "$OUT/llama_ref.txt"

echo "===== nsys cuda_ops ====="
nsys profile -o "$OUT/cuda_ops" --force-overwrite true --stats=true \
  "$ROOT/cuda-ops/build/cuda_ops" > "$OUT/nsys_cuda_ops.txt" 2>&1

echo "===== nsys cuda_infer ====="
nsys profile -o "$OUT/cuda_infer" --force-overwrite true --stats=true \
  "$ROOT/cuda-infer/build/cuda_infer" \
  "$ROOT/cuda-infer/weights" \
  /tmp/cuda-infer-tokens.txt \
  8 \
  > "$OUT/nsys_cuda_infer.txt" 2>&1

echo "===== nsys stats ====="
nsys stats --report cuda_gpu_kern_sum --report cuda_gpu_mem_time_sum --report cuda_api_sum \
  "$OUT/cuda_ops.nsys-rep" > "$OUT/nsys_cuda_ops_stats.txt" 2>&1 || true
nsys stats --report cuda_gpu_kern_sum --report cuda_gpu_mem_time_sum --report cuda_api_sum \
  "$OUT/cuda_infer.nsys-rep" > "$OUT/nsys_cuda_infer_stats.txt" 2>&1 || true

echo "===== ncu cuda_ops ====="
set +e
ncu --target-processes all --launch-count 8 \
  --metrics gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed \
  "$ROOT/cuda-ops/build/cuda_ops" > "$OUT/ncu_cuda_ops.txt" 2>&1
echo "ncu exit $?" | tee -a "$OUT/ncu_cuda_ops.txt"
set -e

echo "profile done: $OUT"
