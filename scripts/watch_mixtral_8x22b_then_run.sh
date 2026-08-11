#!/usr/bin/env bash
# Wait for Mixtral-8x22B ModelScope download, symlink, then launch gate-ahead run.
set -u
LOG=/tmp/mixtral8x22_modelscope.log
WATCH=/tmp/mixtral8x22_run_watcher.log
TARGET=/mnt/home/slliu/llf/Mixtral-8x22B-Instruct-v0.1
RUN_SCRIPT=/mnt/home/slliu/llf/mixtral-offload/scripts/run_mixtral_8x22b_gate_ahead_multigpu.sh
: > "$WATCH"

echo "[watcher] waiting for download done" | tee -a "$WATCH"
while ! grep -q "^done " "$LOG" 2>/dev/null; do
  if ! pgrep -f "download_mixtral_8x22b_modelscope|AI-ModelScope/Mixtral-8x22B" >/dev/null; then
    if grep -q "^done " "$LOG" 2>/dev/null; then
      break
    fi
    echo "[watcher] download process died" | tee -a "$WATCH"
    tail -n 40 "$LOG" >> "$WATCH"
    exit 1
  fi
  du -sh /mnt/home/slliu/llf/modelscope_cache 2>/dev/null | tee -a "$WATCH"
  sleep 120
done

MODEL_SRC=$(grep "^done " "$LOG" | tail -1 | awk '{print $2}')
echo "[watcher] model at $MODEL_SRC" | tee -a "$WATCH"
if [ ! -f "$MODEL_SRC/config.json" ]; then
  echo "[watcher] missing config at $MODEL_SRC" | tee -a "$WATCH"
  exit 1
fi

rm -rf "$TARGET"
ln -sfn "$MODEL_SRC" "$TARGET"
echo "[watcher] symlink $TARGET -> $MODEL_SRC" | tee -a "$WATCH"
ls "$TARGET"/*.safetensors 2>/dev/null | wc -l | tee -a "$WATCH"

nohup "$RUN_SCRIPT" >/dev/null 2>&1 &
echo "[watcher] launched run pid=$!" | tee -a "$WATCH"
