#!/bin/bash
# Slurm copies this script to its spool. Use the submitted repository path.
set -euo pipefail
umask 077
action=${1:?}
shift
: "${SLURM_JOB_ID:?}" "${OPD_STORE:?}" "${OPD_LOGS:?}" "${OPD_REPO:?}"
unset WANDB_API_KEY WANDB_RUN_ID WANDB_RESUME RAY_ADDRESS
mounts="$OPD_REPO:/opd:ro,$OPD_STORE:/storage/miles-opd:rw"
step=(srun --nodes=1 --ntasks=1 --ntasks-per-node=1 --container-workdir=/opd --container-mount-home)
inside=(env -u MILES_DIR -u MEGATRON_PATH OPD_ROOT=/storage/miles-opd PYTHONDONTWRITEBYTECODE=1)
case "$action" in
    stage|extract|prepare|restore|archive|history)
        if [[ $action == archive ]]; then mounts+=",$OPD_LOGS:/opd-logs:ro"; fi
        exec "${step[@]}" --container-image="${OPD_CPU_IMAGE:-python:3.12-slim}" --container-mounts="$mounts" \
            "${inside[@]}" bash /opd/reproduction/cpu.sh "$action" "$@"
        ;;
    convert|teacher|pure|grounded) ;;
    *) exit 2 ;;
esac
OPD_ROOT=$OPD_STORE
if [[ -z ${OPD_IMAGE:-} ]]; then
    source "$OPD_REPO/reproduction/image_env.sh"
    OPD_IMAGE=$image_path
fi
if [[ $OPD_IMAGE == /* ]]; then test -s "$OPD_IMAGE"; fi
case "$OPD_PROFILE" in
    gb) gpus=4 ;;
    h200|b200) gpus=8 ;;
    *) exit 2 ;;
esac
step+=(--container-image="$OPD_IMAGE" --container-mounts="$mounts" --gpus-per-node="$gpus")
if [[ $action == convert ]]; then
    exec "${step[@]}" "${inside[@]}" bash /opd/reproduction/convert.sh
fi
mapfile -t hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
[[ ${#hosts[@]} == $((8 / gpus)) ]]
run=("${inside[@]}" BRR_HEAD_NODE="${hosts[0]}" OPD_PROFILE="$OPD_PROFILE" OPD_RECOVERY="$OPD_RECOVERY"
     OPD_WALL_SECONDS="$OPD_WALL_SECONDS" bash /opd/reproduction/run.sh "$action")
if [[ $gpus == 8 ]]; then
    exec "${step[@]}" --nodelist="${hosts[0]}" "${run[@]}" head
fi
# Two disjoint steps. Stop only the local srun service when its head finishes.
"${step[@]}" --nodelist="${hosts[1]}" "${run[@]}" worker &
worker=$!
"${step[@]}" --nodelist="${hosts[0]}" "${run[@]}" head &
head=$!
status=0
wait -n -p first "$worker" "$head" || status=$?
if [[ $first == "$worker" ]]; then
    echo "Ray worker exited before the head (status $status)" >&2
    kill -TERM "$head" 2>/dev/null || true
    exit 65
fi
kill -TERM "$worker" 2>/dev/null || true
exit "$status"
