#!/bin/bash
# CPU-only fallback for Pyxis configurations that mask the container's /root with the user's HOME.
set -euo pipefail
d=$(mktemp -d)
cd "$d"
mkdir -p lists/partial tools
apt-get -o Dir::State::Lists="$d/lists" -o Dir::Cache="$d" update -qq
apt-get -o Dir::State::Lists="$d/lists" download squashfs-tools liblzo2-2 liblz4-1
for f in *.deb; do
    dpkg-deb -x "$f" tools
done
export LD_LIBRARY_PATH=$d/tools/usr/lib/aarch64-linux-gnu
tools/usr/bin/unsquashfs -no-progress -processors 1 -d extracted "${OPD_ROOT:-/storage/miles-opd}/miles-5bdf935691e4.sqsh" root/Megatron-LM root/torchtitan
cd extracted/root
test -d Megatron-LM/megatron
head -1 Megatron-LM/.git/HEAD
cat Megatron-LM/.git/refs/heads/miles-main 2>/dev/null || :
out=${OPD_ROOT:-/storage/miles-opd}/arm64-deps-5bdf935691e4.tar.gz
test ! -e "$out"
tar --exclude='.git' -czf "$out.$SLURM_JOB_ID" Megatron-LM torchtitan
sha256sum "$out.$SLURM_JOB_ID"
mv -nT "$out.$SLURM_JOB_ID" "$out"
