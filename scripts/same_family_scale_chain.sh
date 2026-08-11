#!/usr/bin/env bash
# End-to-end: after Mixtral-8x22B gate-ahead finishes, download+run DeepSeek-V2, then characterize all 5.
set -u
CHAIN=/tmp/same_family_scale_chain.log
: > "$CHAIN"
MIX_OUT=/mnt/home/slliu/llf/mixtral-offload/runs/gate_input_ahead_prefetch_sharegpt_50_mixtral_8x22b_top2_ahead1_55
DS_OUT=/mnt/home/slliu/llf/mixtral-offload/runs/gate_input_ahead_prefetch_sharegpt_50_deepseek_v2_top6_ahead1_59
DS_LOG=/tmp/deepseek_v2_modelscope.log
DS_TARGET=/mnt/home/slliu/llf/DeepSeek-V2
PY=/mnt/home/slliu/miniconda3/envs/glm52/bin/python
ROOT=/mnt/home/slliu/llf/mixtral-offload

echo "[chain] wait Mixtral-8x22B overall_summary" | tee -a "$CHAIN"
while [ ! -f "$MIX_OUT/overall_summary.json" ]; do
  if ! pgrep -f 'run_mixtral_8x22b_gate_ahead|mixtral_8x22b_instruct|watch_mixtral_8x22b|download_mixtral_8x22b|AI-ModelScope/Mixtral-8x22B' >/dev/null; then
    if [ -f "$MIX_OUT/overall_summary.json" ]; then break; fi
    # still downloading/watching?
    if pgrep -f 'download_mixtral_8x22b|watch_mixtral_8x22b' >/dev/null; then
      :
    elif [ -f "$MIX_OUT/stdout.log" ] && grep -qE 'Traceback|Error|OutOfMemory' "$MIX_OUT/stdout.log"; then
      echo "[chain] Mixtral run failed" | tee -a "$CHAIN"
      tail -n 40 "$MIX_OUT/stdout.log" >> "$CHAIN"
      exit 1
    fi
  fi
  sleep 180
done
echo "[chain] Mixtral-8x22B done" | tee -a "$CHAIN"

echo "[chain] start DeepSeek-V2 download" | tee -a "$CHAIN"
nohup "$ROOT/scripts/download_deepseek_v2_modelscope.sh" >/dev/null 2>&1 &
while ! grep -q "^done " "$DS_LOG" 2>/dev/null; do
  if ! pgrep -f 'download_deepseek_v2_modelscope|deepseek-ai/DeepSeek-V2' >/dev/null; then
    if grep -q "^done " "$DS_LOG" 2>/dev/null; then break; fi
    echo "[chain] DeepSeek download died" | tee -a "$CHAIN"
    tail -n 40 "$DS_LOG" >> "$CHAIN"
    exit 1
  fi
  du -sh /mnt/home/slliu/llf/modelscope_cache 2>/dev/null | tee -a "$CHAIN"
  sleep 180
done
MODEL_SRC=$(grep "^done " "$DS_LOG" | tail -1 | awk '{print $2}')
echo "[chain] DeepSeek at $MODEL_SRC" | tee -a "$CHAIN"
rm -rf "$DS_TARGET"
ln -sfn "$MODEL_SRC" "$DS_TARGET"

echo "[chain] launch DeepSeek-V2 run" | tee -a "$CHAIN"
nohup "$ROOT/scripts/run_deepseek_v2_gate_ahead_multigpu.sh" >/dev/null 2>&1 &
while [ ! -f "$DS_OUT/overall_summary.json" ]; do
  if ! pgrep -f 'run_deepseek_v2_gate_ahead|model-family deepseek_v2' >/dev/null; then
    if [ -f "$DS_OUT/overall_summary.json" ]; then break; fi
    if [ -f "$DS_OUT/stdout.log" ] && grep -qE 'Traceback|OutOfMemoryError' "$DS_OUT/stdout.log"; then
      echo "[chain] DeepSeek run failed" | tee -a "$CHAIN"
      tail -n 60 "$DS_OUT/stdout.log" >> "$CHAIN"
      exit 1
    fi
  fi
  sleep 180
done
echo "[chain] DeepSeek-V2 done" | tee -a "$CHAIN"

echo "[chain] characterize 5 runs" | tee -a "$CHAIN"
cd "$ROOT"
"$PY" scripts/characterize_prefetch_runs.py \
  --run-dir runs/gate_input_ahead_prefetch_sharegpt_50 \
  --run-dir runs/gate_input_ahead_prefetch_sharegpt_50_qwen3_30b_a3b_top8_ahead1_47 \
  --run-dir runs/gate_input_ahead_prefetch_sharegpt_50_mixtral_8x7b_top2_ahead1_31 \
  --run-dir runs/gate_input_ahead_prefetch_sharegpt_50_mixtral_8x22b_top2_ahead1_55 \
  --run-dir runs/gate_input_ahead_prefetch_sharegpt_50_deepseek_v2_top6_ahead1_59 \
  --output-dir reports/prefetch_characterization/sharegpt50_same_family_scale \
  --tau 0.6 --tau 0.5 \
  | tee -a "$CHAIN"

echo "[chain] ALL_DONE" | tee -a "$CHAIN"
