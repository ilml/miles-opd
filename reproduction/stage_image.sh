#!/bin/bash
# Run in python:3.12-slim (Debian trixie) on a CPU node matching the GPU hosts.
# All layer extraction happens in node-local /tmp. Publish one shared squashfs file.
set -euo pipefail
script=$(realpath "$(dirname "$0")/stage_image.py")
source "$(dirname "$script")/image_env.sh"
dst=$image_path
[[ ! -e "$dst" && ! -L "$dst" ]]
d=$(mktemp -d)
cd "$d"
mkdir -p lists/partial tools
apt-get -o Dir::State::Lists="$d/lists" -o Dir::Cache="$d" update -qq
apt-get -o Dir::State::Lists="$d/lists" download umoci squashfs-tools liblzo2-2 liblz4-1
for pkg in *.deb; do dpkg-deb -x "$pkg" tools; done
export PATH="$d/tools/usr/bin:$PATH"
export LD_LIBRARY_PATH="$d/tools/usr/lib/$image_multiarch"
export HOME="$d"
python3 -u "$script"
temp="$dst.$SLURM_JOB_ID"
[[ ! -e "$temp" && ! -L "$temp" ]]
mksquashfs rootfs "$temp" -noappend -all-root -no-progress -processors 1 -noI -noD -noF -noX -no-duplicates -exit-on-error
unsquashfs -cat "$temp" etc/rc | head -n 10
mv -nT "$temp" "$dst"
test ! -e "$temp"
echo "Ready $dst"
