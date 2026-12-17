#!/bin/bash
# Run inside the CPU image, with the checkout and shared experiment mounted.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
action=$1
shift
export OPD_ROOT=${OPD_ROOT:-/storage/miles-opd}
export PYTHONDONTWRITEBYTECODE=1
case "$action" in
    stage) exec bash reproduction/stage_image.sh ;;
    extract) exec bash reproduction/extract_runtime.sh ;;
    prepare) exec python3 -u reproduction/prepare.py "$OPD_ROOT" ;;
    restore|archive|history) ;;
    *) exit 2 ;;
esac
unset WANDB_API_KEY WANDB_RUN_ID WANDB_RESUME NETRC WANDB_IDENTITY_TOKEN_FILE WANDB_CREDENTIALS_FILE
export WANDB_BASE_URL=https://api.wandb.ai WANDB_MODE=online
python3 -c 'import netrc; assert netrc.netrc().authenticators("api.wandb.ai"), "Mount private ~/.netrc"'
d=$(mktemp -d)
python3 -m pip install --disable-pip-version-check --no-cache-dir -q -t "$d" wandb==0.23.1
export PYTHONPATH="$d"
case "$action" in
    restore) exec python3 -u reproduction/restore_base.py --root "$OPD_ROOT" ;;
    archive) exec python3 -u reproduction/upload.py "$@" --root "$OPD_ROOT" ;;
    history) exec python3 -u reproduction/history.py "$@" ;;
esac
