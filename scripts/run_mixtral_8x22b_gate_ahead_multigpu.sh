#!/usr/bin/env bash
set -u
cd /mnt/home/slliu/llf/mixtral-offload
OUT=runs/gate_input_ahead_prefetch_sharegpt_50_mixtral_8x22b_top2_ahead1_55
mkdir -p "$OUT"

if [ -f "$OUT/stdout.log" ] && grep -q OutOfMemoryError "$OUT/stdout.log" 2>/dev/null; then
  cp -f "$OUT/stdout.log" "$OUT/stdout.oom_failed.log"
fi
rm -f "$OUT/gate_input_ahead_prefetch_records.jsonl.gz" \
      "$OUT/generated_samples.jsonl" \
      "$OUT/metadata.json" \
      "$OUT/overall_summary.json"
rm -f "$OUT"/*.csv 2>/dev/null || true
: > "$OUT/stdout.log"

# 8x22B ~281GB bf16: 5 empty A100s (avoid busy GPU 2/7)
export CUDA_VISIBLE_DEVICES=0,1,3,4,5
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec >>"$OUT/stdout.log" 2>&1
exec /mnt/home/slliu/miniconda3/envs/glm52/bin/python -u base/run_hidden_state_unified_suite.py \
  --model-family mixtral_8x22b_instruct_v0_1 \
  --model-path /mnt/home/slliu/llf/Mixtral-8x22B-Instruct-v0.1 \
  --dataset-path ShareGPT_V3_unfiltered_cleaned_split.json \
  --dataset-format json \
  --dataset-text-key auto \
  --max-samples 50 \
  --max-input-tokens 1024 \
  --max-new-tokens 64 \
  --ahead-offsets 1-55 \
  --analysis-top-k-max 2 \
  --quantization none \
  --multi-gpu \
  --gpu-memory 72GiB \
  --dtype bf16 \
  --device cuda:0 \
  --local-files-only \
  --require-all-cuda \
  --save-records \
  --report-every 5 \
  --output-dir "$OUT"
