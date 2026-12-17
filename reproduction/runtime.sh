# Source in each Miles container. Pyxis can mount the user's home over /root.
export MEGATRON_PATH=${MEGATRON_PATH:-/root/Megatron-LM}
if [[ ! -d "$MEGATRON_PATH/megatron" ]]; then
    source "$(dirname "${BASH_SOURCE[0]}")/image_env.sh"
    runtime_dir=/tmp/opd-$SLURM_JOB_ID/runtime
    mkdir -p "$runtime_dir"
    tar --no-same-owner -xzf "$runtime_archive" -C "$runtime_dir"
    export MEGATRON_PATH=$runtime_dir/Megatron-LM
fi
test -d "$MEGATRON_PATH/megatron"
export PYTHONPATH="$MILES_DIR:$MEGATRON_PATH:$(dirname "$MEGATRON_PATH")/torchtitan"
