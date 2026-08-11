#!/usr/bin/env bash
set -u
cd /mnt/home/slliu/llf/mixtral-offload
OUT=runs/gate_input_ahead_prefetch_sharegpt_50_deepseek_v4_flash_top6_ahead1_42
mkdir -p "$OUT"

if [ -f "$OUT/stdout.log" ] && grep -qE 'OutOfMemoryError|Model is not fully resident|Error|Traceback' "$OUT/stdout.log" 2>/dev/null; then
  cp -f "$OUT/stdout.log" "$OUT/stdout.prev_failed.log"
fi
rm -f "$OUT/gate_input_ahead_prefetch_records.jsonl.gz" \
      "$OUT/generated_samples.jsonl" \
      "$OUT/metadata.json" \
      "$OUT/overall_summary.json"
rm -f "$OUT"/*.csv 2>/dev/null || true
: > "$OUT/stdout.log"

# DeepSeek-V4-Flash ~167GB FP4/FP8: A100 (cc8.0) dequants to bf16 (~500GB+).
# Eager CSA attention with index_topk=512 blows up at seq=1024 (~tens of GiB
# attn scores), so keep max-input-tokens=256 on A100 / transformers eager.
# Leave GPU headroom for expert pack load + activations.
# L=43 MoE layers → ahead 1..(L-1)=42; k=6, E=256.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,0,3,7}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec >>"$OUT/stdout.log" 2>&1
# Needs torch>=2.10 (float8_e8m0fnu / float4) + transformers>=5.8 (deepseek_v4).
exec /mnt/home/slliu/miniconda3/envs/dsv4/bin/python -u base/run_hidden_state_unified_suite.py \
  --model-family deepseek_v4_flash \
  --model-path /mnt/home/slliu/llf/DeepSeek-V4-Flash-0731 \
  --dataset-path ShareGPT_V3_unfiltered_cleaned_split.json \
  --dataset-format json \
  --dataset-text-key auto \
  --max-samples 50 \
  --max-input-tokens 256 \
  --max-new-tokens 64 \
  --ahead-offsets 1-42 \
  --analysis-top-k-max 6 \
  --quantization none \
  --multi-gpu \
  --gpu-memory 40GiB,40GiB,40GiB,40GiB,40GiB \
  --allow-cpu-spill \
  --cpu-memory 280GiB \
  --offload-folder "$OUT/_hf_offload" \
  --dtype bf16 \
  --device cuda:0 \
  --local-files-only \
  --save-records \
  --report-every 5 \
  --output-dir "$OUT"
