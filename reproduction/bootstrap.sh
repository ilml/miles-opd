#!/bin/bash
# Keep Miles as a separate, immutable checkout outside the tracked project.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
rev=7780d4afbb6b50a4ec465a0b027cbc5efb826753
dst=${MILES_DIR:-$repo/.deps/miles}
if [[ ! -e "$dst" ]]; then
    git init -q "$dst"
    git -C "$dst" remote add origin https://github.com/radixark/miles.git
fi
test -d "$dst/.git"
if ! git -C "$dst" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$dst" fetch -q --depth 1 https://github.com/radixark/miles.git "$rev"
    git -C "$dst" checkout -q --detach "$rev"
fi
if [[ $(git -C "$dst" rev-parse HEAD) != "$rev" ]]; then
    echo "Expected Miles $rev. Choose an empty MILES_DIR or a checkout of that revision." >&2
    exit 1
fi
git -C "$dst" diff --exit-code --quiet "$rev" --
echo "Using Miles $rev in $dst"
