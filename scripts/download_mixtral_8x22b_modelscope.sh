#!/usr/bin/env bash
set -u
LOG=/tmp/mixtral8x22_modelscope.log
exec >"$LOG" 2>&1
echo "start modelscope Mixtral-8x22B safetensors-only"
/mnt/home/slliu/miniconda3/envs/glm52/bin/python -u - <<'PY'
from modelscope.hub.snapshot_download import snapshot_download
print("start modelscope Mixtral-8x22B safetensors-only", flush=True)
path = snapshot_download(
    "AI-ModelScope/Mixtral-8x22B-Instruct-v0.1",
    cache_dir="/mnt/home/slliu/llf/modelscope_cache",
    ignore_file_pattern=[r".*\.pt$", r"consolidated.*", r"pytorch_model.*"],
    max_workers=8,
)
print("done", path, flush=True)
PY
