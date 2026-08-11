#!/usr/bin/env bash
set -u
LOG=/tmp/deepseek_v2_shard07.log
exec >"$LOG" 2>&1
echo "resume DeepSeek-V2 missing shard 00007"
# remove incomplete so modelscope re-fetches cleanly if needed
INC=/mnt/home/slliu/llf/modelscope_cache/models/deepseek-ai--DeepSeek-V2/snapshots/master/model-00007-of-000055.safetensors.incomplete
rm -f "$INC"
/mnt/home/slliu/miniconda3/envs/glm52/bin/python -u - <<'PY'
from modelscope.hub.snapshot_download import snapshot_download
print("start resume DeepSeek-V2 allow shard07", flush=True)
path = snapshot_download(
    "deepseek-ai/DeepSeek-V2",
    cache_dir="/mnt/home/slliu/llf/modelscope_cache",
    allow_file_pattern=[r"model-00007-of-000055\.safetensors", r"model\.safetensors\.index\.json", r"config\.json"],
    max_workers=2,
)
print("done", path, flush=True)
from pathlib import Path
p = Path(path) / "model-00007-of-000055.safetensors"
print("shard07_exists", p.exists(), "size", p.stat().st_size if p.exists() else None, flush=True)
PY
