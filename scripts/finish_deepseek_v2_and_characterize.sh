#!/usr/bin/env bash
# Wait until DeepSeek-V2 shard 00007 exists and is complete (~8.60GB), then run + characterize.
set -u
CHAIN=/tmp/dsv2_finish_chain.log
OUT=/mnt/home/slliu/llf/mixtral-offload/runs/gate_input_ahead_prefetch_sharegpt_50_deepseek_v2_top6_ahead1_59
ROOT=/mnt/home/slliu/llf/mixtral-offload
PY=/mnt/home/slliu/miniconda3/envs/glm52/bin/python
SHARD=/mnt/home/slliu/llf/DeepSeek-V2/model-00007-of-000055.safetensors
# expected ~8.60GiB; accept >= 8.0e9
MIN_BYTES=8000000000
: > "$CHAIN"

echo "[chain] wait for complete shard07 (>=${MIN_BYTES} bytes)" | tee -a "$CHAIN"
while true; do
  if [ -f "$SHARD" ]; then
    SZ=$(stat -c%s "$SHARD")
    echo "[chain] shard07 size=$SZ" | tee -a "$CHAIN"
    if [ "$SZ" -ge "$MIN_BYTES" ]; then
      break
    fi
  else
    INC="${SHARD}.incomplete"
    if [ -f "$INC" ]; then
      echo "[chain] incomplete=$(stat -c%s "$INC")" | tee -a "$CHAIN"
    else
      echo "[chain] waiting (no incomplete either)" | tee -a "$CHAIN"
    fi
  fi
  # ensure a downloader is still around; if not and incomplete exists, restart download
  if ! pgrep -f 'model_file_download|download_deepseek_v2_shard07|model-00007-of-000055' >/dev/null; then
    if [ ! -f "$SHARD" ]; then
      echo "[chain] restarting shard07 file download" | tee -a "$CHAIN"
      nohup "$PY" -u -c "
from modelscope.hub.file_download import model_file_download
import os
print('restart file download', flush=True)
path = model_file_download(
    model_id='deepseek-ai/DeepSeek-V2',
    file_path='model-00007-of-000055.safetensors',
    cache_dir='/mnt/home/slliu/llf/modelscope_cache',
)
print('done', path, os.path.getsize(path) if os.path.exists(path) else None, flush=True)
" >> /tmp/deepseek_v2_shard07_file.log 2>&1 &
    fi
  fi
  sleep 60
done

N=$(ls /mnt/home/slliu/llf/DeepSeek-V2/model-*-of-*.safetensors 2>/dev/null | wc -l)
echo "[chain] safetensors_count=$N" | tee -a "$CHAIN"
if [ "$N" -lt 55 ]; then
  echo "[chain] incomplete model files" | tee -a "$CHAIN"
  exit 1
fi

echo "[chain] launch DeepSeek-V2 run" | tee -a "$CHAIN"
nohup "$ROOT/scripts/run_deepseek_v2_gate_ahead_multigpu.sh" >/dev/null 2>&1 &
echo "[chain] run_pid=$!" | tee -a "$CHAIN"

while [ ! -f "$OUT/overall_summary.json" ]; do
  if ! pgrep -f -- '--model-family deepseek_v2' >/dev/null; then
    if [ -f "$OUT/overall_summary.json" ]; then break; fi
    if [ -f "$OUT/stdout.log" ] && grep -qE 'Traceback|OutOfMemoryError|FileNotFoundError' "$OUT/stdout.log"; then
      echo "[chain] DeepSeek run failed" | tee -a "$CHAIN"
      tail -n 80 "$OUT/stdout.log" >> "$CHAIN"
      exit 1
    fi
  fi
  sleep 120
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
