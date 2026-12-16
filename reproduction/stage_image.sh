#!/bin/bash
# Run in python:3.12-slim (Debian trixie ARM64) on a CPU node.
# All layer extraction happens in node-local /tmp. Publish one shared squashfs file.
set -euo pipefail
script=$(realpath "$(dirname "$0")/stage_image.py")
dst=${OPD_ROOT:-/storage/miles-opd}/miles-5bdf935691e4.sqsh
test ! -e "$dst"
d=$(mktemp -d)
cd "$d"
mkdir -p lists/partial tools
apt-get -o Dir::State::Lists="$d/lists" -o Dir::Cache="$d" update -qq
apt-get -o Dir::State::Lists="$d/lists" download umoci squashfs-tools liblzo2-2 liblz4-1
for pkg in *.deb; do dpkg-deb -x "$pkg" tools; done
export PATH="$d/tools/usr/bin:$PATH"
export LD_LIBRARY_PATH="$d/tools/usr/lib/aarch64-linux-gnu"
export HOME="$d"
python3 -u "$script"
temp="$dst.$SLURM_JOB_ID"
test ! -e "$temp"
mksquashfs rootfs "$temp" -noappend -all-root -no-progress -processors 1 -noI -noD -noF -noX -no-duplicates -exit-on-error
unsquashfs -cat "$temp" etc/rc | head -n 10
mv -nT "$temp" "$dst"
test ! -e "$temp"
echo "Ready $dst"
