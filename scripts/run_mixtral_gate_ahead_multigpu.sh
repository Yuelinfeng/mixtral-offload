#!/usr/bin/env bash
set -u
cd /mnt/home/slliu/llf/mixtral-offload
OUT=runs/gate_input_ahead_prefetch_sharegpt_50_mixtral_8x7b_top2_ahead1_31
mkdir -p "$OUT"

# Cleanup previous partial run artifacts (keep oom log if present).
# Do this BEFORE opening stdout.log.
if [ -f "$OUT/stdout.log" ] && grep -q OutOfMemoryError "$OUT/stdout.log" 2>/dev/null; then
  cp -f "$OUT/stdout.log" "$OUT/stdout.oom_failed.log"
fi
rm -f "$OUT/gate_input_ahead_prefetch_records.jsonl.gz" \
      "$OUT/generated_samples.jsonl" \
      "$OUT/metadata.json" \
      "$OUT/overall_summary.json"
rm -f "$OUT"/*.csv 2>/dev/null || true
: > "$OUT/stdout.log"

export CUDA_VISIBLE_DEVICES=1,3,4
exec >>"$OUT/stdout.log" 2>&1
exec /mnt/home/slliu/miniconda3/envs/glm52/bin/python -u base/run_hidden_state_unified_suite.py \
  --model-family mixtral_8x7b_instruct_v0_1 \
  --model-path /mnt/home/slliu/llf/Mixtral-8x7B-Instruct-v0.1 \
  --dataset-path ShareGPT_V3_unfiltered_cleaned_split.json \
  --dataset-format json \
  --dataset-text-key auto \
  --max-samples 50 \
  --max-input-tokens 1024 \
  --max-new-tokens 64 \
  --ahead-offsets 1-31 \
  --analysis-top-k-max 2 \
  --quantization none \
  --multi-gpu \
  --gpu-memory 75GiB \
  --dtype bf16 \
  --device cuda:0 \
  --local-files-only \
  --require-all-cuda \
  --save-records \
  --report-every 5 \
  --output-dir "$OUT"
