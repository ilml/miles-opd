#!/bin/bash
set -euo pipefail
umask 077
scripts=$(cd "$(dirname "$0")" && pwd)
export MILES_DIR=${MILES_DIR:-$(cd "$scripts/.." && pwd)/.deps/miles}
test -f "$MILES_DIR/train.py"
source "$scripts/runtime.sh"
export PYTHONDONTWRITEBYTECODE=1 WORLD_SIZE=1 RANK=0 LOCAL_RANK=0
export XDG_CACHE_HOME=/tmp/opd-$SLURM_JOB_ID HF_HUB_OFFLINE=1
export HF_HOME=$XDG_CACHE_HOME/hf
export TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton
mkdir -p "$XDG_CACHE_HOME"
root=${OPD_ROOT:-/storage/miles-opd}
test -s "$root/inputs.json"
src=$root/models/Qwen3.5-35B-A3B
dest=${src}_torch_dist
test ! -e "$dest"
nvidia-smi --query-gpu=name,memory.total --format=csv
which python3
python3 -c 'import torch, importlib.metadata as m; print(torch.__version__, m.version("sglang"), m.version("ray"))'
test -d "$MEGATRON_PATH/megatron"
tmp="$dest.$SLURM_JOB_ID"
test ! -e "$tmp"
bash "$MILES_DIR/examples/on_policy_distillation/qwen3_5_35b_selfdistill/convert_gb200.sh" "$src" "$tmp"
test "$(cat "$tmp/latest_checkpointed_iteration.txt")" = release
test -s "$tmp/release/.metadata"
mv -Tn "$tmp" "$dest"
test ! -e "$tmp"
