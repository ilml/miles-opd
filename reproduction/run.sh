#!/bin/bash
# One Ray head and, for the two-node GB profile, one worker.
set -euo pipefail
umask 077
phase=${1:?teacher|pure|grounded}
role=${2:?head|worker}
case "$phase" in teacher|pure|grounded) ;; *) exit 2 ;; esac
export OPD_PROFILE=${OPD_PROFILE:-gb}
case "$OPD_PROFILE" in
    gb) gpus=4; export NCCL_MNNVL_ENABLE=1 NCCL_NVLS_ENABLE=0 ;;
    h200|b200) gpus=8; [[ $role == head ]] ;;
    *) echo "Expected OPD_PROFILE=gb, h200 or b200" >&2; exit 2 ;;
esac
scripts=$(cd "$(dirname "$0")" && pwd)
export MILES_DIR=${MILES_DIR:-$(cd "$scripts/.." && pwd)/.deps/miles}
test -f "$MILES_DIR/train.py"
cd "$MILES_DIR"
source "$scripts/runtime.sh"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 RAY_USAGE_STATS_ENABLED=0
export XDG_CACHE_HOME=/tmp/opd-$SLURM_JOB_ID
export HF_HOME=$XDG_CACHE_HOME/hf HF_HUB_OFFLINE=1
export WANDB_DIR=$XDG_CACHE_HOME/wandb WANDB_ENTITY=nvidia-nemo-framework WANDB_PROJECT=miles-opd
export TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton TORCH_EXTENSIONS_DIR=$XDG_CACHE_HOME/extensions
export WANDB_CACHE_DIR=$XDG_CACHE_HOME/artifacts WANDB_DATA_DIR=$XDG_CACHE_HOME/data
export CUDA_DEVICE_MAX_CONNECTIONS=1 WANDB_MODE=online WANDB_BASE_URL=https://api.wandb.ai
export PROMETHEUS_PORT=9090
unset WANDB_API_KEY WANDB_RUN_ID WANDB_RESUME RAY_ADDRESS OPD_SAVE_TRIGGER
mkdir -p "$WANDB_DIR" "$TRITON_CACHE_DIR"
head_ip=$(getent ahostsv4 "$BRR_HEAD_NODE" | awk 'NR==1{print $1}')
my_ip=$(getent ahostsv4 "$(hostname)" | awk 'NR==1{print $1}')
test -n "$my_ip" && test -n "$head_ip"
export NO_PROXY="localhost,127.0.0.1,$head_ip,$my_ip,$BRR_HEAD_NODE,$(hostname),${NO_PROXY:-}"
export no_proxy=$NO_PROXY
echo "Job $SLURM_JOB_ID, $phase $role, $(hostname), head=$BRR_HEAD_NODE"
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 - <<'PY'
import netrc
assert netrc.netrc().authenticators("api.wandb.ai"), "Mount the user .netrc"
PY
ports=(
  --min-worker-port=2000 --max-worker-port=2999
  --node-manager-port=1302 --object-manager-port=1304 --runtime-env-agent-port=1306
  --dashboard-agent-grpc-port=1308 --dashboard-agent-listen-port=1312 --metrics-export-port=1310
  --num-gpus="$gpus" --disable-usage-stats --node-ip-address="$my_ip"
)
if [[ $role == worker ]]; then
    python3 - "$head_ip" <<'PY'
import socket, sys, time
deadline = time.monotonic() + 900
while time.monotonic() < deadline:
    try:
        with socket.create_connection((sys.argv[1],1200),timeout=3):
            break
    except OSError:
        time.sleep(3)
else:
    sys.exit("Head GCS unavailable")
PY
    exec ray start --address="$head_ip:1200" "${ports[@]}" --block
fi
[[ $role == head && $my_ip == "$head_ip" ]]
root=${OPD_ROOT:-/storage/miles-opd}
test "$(cat "$root/models/Qwen3.5-35B-A3B_torch_dist/latest_checkpointed_iteration.txt")" = release
last=11
if [[ $phase == teacher ]]; then last=19; fi
tracker="$root/$phase/latest_checkpointed_iteration.txt"
if [[ -f $tracker ]]; then
    current=$(cat "$tracker")
    if [[ ! $current =~ ^[0-9]+$ ]] || (( current >= last )); then
        echo "Check $tracker and the final W&B eval before proceeding. Refusing an invalid or empty run." >&2
        exit 1
    fi
fi
if [[ $phase != teacher ]]; then
    test "$(cat "$root/teacher/latest_checkpointed_iteration.txt")" = 19
    test "$(cat "$root/teacher-step5/latest_checkpointed_iteration.txt")" = 4
    test "$root/teacher-step5/iter_0000004" -ef "$root/teacher/iter_0000004"
    test -s "$root/teacher-step5/iter_0000004/.metadata"
fi
ray start --head --port=1200 --ray-client-server-port=1201 --dashboard-port=8265 --include-dashboard=True "${ports[@]}"
python3 - "$gpus" <<'PY'
import ray, socket, sys, time
gpus = int(sys.argv[1])
ray.init(address="auto")
deadline = time.monotonic() + 900
while time.monotonic() < deadline:
    alive = [n for n in ray.nodes() if n["Alive"]]
    if len(alive) == 8 // gpus and all(n["Resources"].get("GPU") == gpus for n in alive):
        hosts = [socket.getfqdn(n["NodeManagerAddress"]) for n in alive]
        print("Ray ready on", hosts, flush=True)
        if all(h.startswith("nvl72d") for h in hosts):
            assert len({h.split("-")[0] for h in hosts}) == 1, hosts
        break
    time.sleep(5)
else:
    raise SystemExit(f"Expected {8 // gpus} node(s) with {gpus} GPUs per node")
ray.shutdown()
PY
# Request one additional recovery checkpoint near the end of a batch slot.
# The Ray driver runs on the head, so the sentinel belongs on its local /tmp.
if [[ ${OPD_RECOVERY:-auto} == 1 || ( ${OPD_RECOVERY:-auto} == auto && ${SLURM_JOB_PARTITION:-batch} == batch ) ]]; then
    export OPD_SAVE_TRIGGER="$XDG_CACHE_HOME/save-$phase-$BASHPID"
    now=$(date +%s)
    end=${SLURM_JOB_END_TIME:-$(( ${SLURM_JOB_START_TIME:-now} + ${OPD_WALL_SECONDS:-14400} ))}
    delay=$((end - now - 75 * 60))
    echo "Requesting one recovery checkpoint in $((delay > 0 ? delay : 0)) seconds"
    python3 - "$delay" "$OPD_SAVE_TRIGGER" <<'PY' &
import sys, time
from pathlib import Path
time.sleep(max(0, int(sys.argv[1])))
Path(sys.argv[2]).touch(exist_ok=False)
print("Requested recovery checkpoint", flush=True)
PY
    timer=$!
    trap 'kill "$timer" 2>/dev/null || true' EXIT
fi
python3 "$scripts/launch.py" "$phase" --root "$root"
test "$(cat "$tracker")" = "$last"
if [[ $phase == teacher ]]; then
    # Publish exactly once before Slurm releases the two afterok dependencies.
    python3 "$scripts/pin_teacher.py" --root "$root"
fi
