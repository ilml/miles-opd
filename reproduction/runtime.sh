# Source in each Miles container. Pyxis can mount the user's home over /root.
export MEGATRON_PATH=${MEGATRON_PATH:-/root/Megatron-LM}
if [[ ! -d "$MEGATRON_PATH/megatron" ]]; then
    runtime_dir=/tmp/opd-$SLURM_JOB_ID/runtime
    archive=${OPD_ROOT:-/storage/miles-opd}/arm64-deps-5bdf935691e4.tar.gz
    mkdir -p "$runtime_dir"
    tar --no-same-owner -xzf "$archive" -C "$runtime_dir"
    export MEGATRON_PATH=$runtime_dir/Megatron-LM
fi
test -d "$MEGATRON_PATH/megatron"
export PYTHONPATH="$MILES_DIR:$MEGATRON_PATH:$(dirname "$MEGATRON_PATH")/torchtitan"
