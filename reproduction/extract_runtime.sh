#!/bin/bash
# CPU-only fallback for Pyxis configurations that mask the container's /root with the user's HOME.
set -euo pipefail
source "$(dirname "$0")/image_env.sh"
out=$runtime_archive
temp="$out.$SLURM_JOB_ID"
test -s "$image_path"
[[ ! -e "$out" && ! -L "$out" && ! -e "$temp" && ! -L "$temp" ]]
d=$(mktemp -d)
cd "$d"
mkdir -p lists/partial tools
apt-get -o Dir::State::Lists="$d/lists" -o Dir::Cache="$d" update -qq
apt-get -o Dir::State::Lists="$d/lists" download squashfs-tools liblzo2-2 liblz4-1
for f in *.deb; do
    dpkg-deb -x "$f" tools
done
export LD_LIBRARY_PATH="$d/tools/usr/lib/$image_multiarch"
tools/usr/bin/unsquashfs -no-progress -processors 1 -d extracted "$image_path" root/Megatron-LM root/torchtitan
cd extracted/root
test -d Megatron-LM/megatron
head -1 Megatron-LM/.git/HEAD
cat Megatron-LM/.git/refs/heads/miles-main 2>/dev/null || :
tar --exclude='.git' -czf "$temp" Megatron-LM torchtitan
sha256sum "$temp"
mv -nT "$temp" "$out"
test ! -e "$temp"
