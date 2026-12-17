# Source on a CPU or GPU node with the same architecture as the training nodes.
image_info=$(python3 "$(dirname "${BASH_SOURCE[0]}")/stage_image.py" --image-info) || return 1
read -r image_arch image_multiarch image_digest <<< "$image_info"
image_id=${image_digest#sha256:}
image_path=${OPD_ROOT:-/storage/miles-opd}/miles-${image_id:0:12}.sqsh
runtime_archive=${OPD_ROOT:-/storage/miles-opd}/${image_arch}-deps-${image_id:0:12}.tar.gz
