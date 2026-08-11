#!/usr/bin/env bash
set -u
cd /mnt/home/slliu/llf/mixtral-offload
OUT=runs/gate_input_ahead_prefetch_sharegpt_50_deepseek_v2_top6_ahead1_59
mkdir -p "$OUT"

if [ -f "$OUT/stdout.log" ] && grep -qE 'OutOfMemoryError|Model is not fully resident' "$OUT/stdout.log" 2>/dev/null; then
  cp -f "$OUT/stdout.log" "$OUT/stdout.prev_failed.log"
fi
rm -f "$OUT/gate_input_ahead_prefetch_records.jsonl.gz" \
      "$OUT/generated_samples.jsonl" \
      "$OUT/metadata.json" \
      "$OUT/overall_summary.json"
rm -f "$OUT"/*.csv 2>/dev/null || true
: > "$OUT/stdout.log"

# DeepSeek-V2 ~441GB: 7 GPUs + small CPU spill (plan allows limited CPU if needed).
# No --require-all-cuda; metadata records multi_gpu + cpu_memory.
export CUDA_VISIBLE_DEVICES=0,1,3,4,5,6,7
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec >>"$OUT/stdout.log" 2>&1
exec /mnt/home/slliu/miniconda3/envs/glm52/bin/python -u base/run_hidden_state_unified_suite.py \
  --model-family deepseek_v2 \
  --model-path /mnt/home/slliu/llf/DeepSeek-V2 \
  --dataset-path ShareGPT_V3_unfiltered_cleaned_split.json \
  --dataset-format json \
  --dataset-text-key auto \
  --max-samples 50 \
  --max-input-tokens 1024 \
  --max-new-tokens 64 \
  --ahead-offsets 1-59 \
  --analysis-top-k-max 6 \
  --quantization none \
  --multi-gpu \
  --gpu-memory 78GiB,78GiB,78GiB,78GiB,78GiB,74GiB,62GiB \
  --allow-cpu-spill \
  --cpu-memory 64GiB \
  --dtype bf16 \
  --device cuda:0 \
  --local-files-only \
  --save-records \
  --report-every 5 \
  --output-dir "$OUT"
