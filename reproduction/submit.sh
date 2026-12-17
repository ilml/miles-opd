#!/bin/bash
# For sites with direct Slurm + Pyxis access. Run from the repository root.
set -euo pipefail
umask 077
dry=0
if [[ ${1:-} == --dry-run ]]; then dry=1; shift; fi
action=${1:?See ONBOARD.md for setup, train, resume and upload examples}
shift
export OPD_STORE=${OPD_STORE:?Absolute shared experiment directory required}
export OPD_LOGS=${OPD_LOGS:?Absolute private shared log directory required}
export OPD_PROFILE=${OPD_PROFILE:-gb}
export OPD_REPO=$(pwd -P)
for path in "$OPD_REPO" "$OPD_STORE" "$OPD_LOGS"; do
    [[ $path =~ ^/[a-zA-Z0-9_./+-]+$ && -d $path ]] || { echo "Invalid mount directory: $path" >&2; exit 2; }
done
[[ -w $OPD_STORE && -w $OPD_LOGS && -f reproduction/slurm_job.sh && -f .deps/miles/train.py ]]
unset WANDB_API_KEY WANDB_RUN_ID WANDB_RESUME NETRC WANDB_IDENTITY_TOKEN_FILE WANDB_CREDENTIALS_FILE
case "$OPD_PROFILE" in
    gb) nodes=2; gpus=4 ;;
    h200|b200) nodes=1; gpus=8 ;;
    *) echo "Use OPD_PROFILE=gb, h200 or b200" >&2; exit 2 ;;
esac
common=(--parsable --export=ALL --ntasks-per-node=1 --chdir="$OPD_LOGS" --output="$OPD_LOGS/slurm-%j.out")
if [[ -n ${OPD_ACCOUNT:-} ]]; then common+=(--account="$OPD_ACCOUNT"); fi
submit() {
    local name=$1 output
    shift
    local cmd=(sbatch "${common[@]}" --job-name="miles-$name" "$@")
    if (( dry )); then
        printf '%q ' "${cmd[@]}" >&2
        printf '\n' >&2
        echo 123456
        return
    fi
    output=$("${cmd[@]}") || return
    # Federated Slurm may append a cluster name after a semicolon.
    output=${output%%;*}
    [[ $output =~ ^[0-9]+$ ]] || { echo "Check squeue before retrying. Unexpected sbatch output." >&2; return 1; }
    echo "$output"
}
job="$OPD_REPO/reproduction/slurm_job.sh"
cpu_flags=()
gpu_flags=()
if [[ -n ${OPD_CPU_CONSTRAINT:-} ]]; then cpu_flags+=(--constraint="$OPD_CPU_CONSTRAINT"); fi
if [[ -n ${OPD_CONSTRAINT:-} ]]; then gpu_flags+=(--constraint="$OPD_CONSTRAINT"); fi
case "$action" in
    stage|extract|prepare|restore|archive|history)
        submit "$action" --nodes=1 --partition="${OPD_CPU_PARTITION:?}" "${cpu_flags[@]}" \
            --time="${OPD_CPU_TIME:-12:00:00}" "$job" "$action" "$@"
        ;;
    convert)
        submit convert --partition="${OPD_GPU_PARTITION:?}" "${gpu_flags[@]}" --nodes=1 --gpus-per-node="$gpus" \
            --exclusive --time="${OPD_CONVERT_TIME:-02:00:00}" "$job" convert
        ;;
    train|teacher|pure|grounded)
        limit=${OPD_TRAIN_TIME:-04:00:00}
        [[ $limit =~ ^([0-9]+):([0-5][0-9]):([0-5][0-9])$ ]] || { echo 'Use HH:MM:SS' >&2; exit 2; }
        export OPD_WALL_SECONDS=$((10#${BASH_REMATCH[1]}*3600 + 10#${BASH_REMATCH[2]}*60 + 10#${BASH_REMATCH[3]}))
        export OPD_RECOVERY=${OPD_RECOVERY:-1}
        [[ $OPD_RECOVERY == 0 || $OPD_RECOVERY == 1 ]]
        gpu=(--partition="${OPD_GPU_PARTITION:?}" "${gpu_flags[@]}" --nodes="$nodes" --gpus-per-node="$gpus" --exclusive --time="$limit")
        if [[ $nodes == 2 && -n ${OPD_SEGMENT:-} ]]; then gpu+=(--segment="$OPD_SEGMENT"); fi
        if [[ $action == train ]]; then
            [[ $# == 0 ]]
            parent=$(submit teacher "${gpu[@]}" "$job" teacher)
            if (( ! dry )); then echo "teacher=$parent"; fi
            for phase in pure grounded; do
                id=$(submit "$phase" "${gpu[@]}" --dependency="afterok:$parent" "$job" "$phase")
                if (( ! dry )); then echo "$phase=$id"; fi
            done
        else
            if [[ $# != 0 ]]; then
                [[ $action != teacher && $# == 1 && $1 =~ ^[0-9]+$ ]] || exit 2
                gpu+=(--dependency="afterok:$1")
            fi
            submit "$action" "${gpu[@]}" "$job" "$action"
        fi
        ;;
    *) echo "Unknown action $action. See ONBOARD.md." >&2; exit 2 ;;
esac
