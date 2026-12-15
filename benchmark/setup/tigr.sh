#!/bin/bash
# Fetches Tigr at the pinned commit and builds its bfs and sssp for the benchmark GPU. No source changes: only the
# CUDA architecture flag of its Makefile is overridden.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../config.sh"

src=$BENCH_DEPS/tigr
if [[ ! -d $src/.git ]]; then
  mkdir -p "$BENCH_DEPS"
  git clone "$TIGR_REPO" "$src"
fi
git -C "$src" fetch --quiet origin
git -C "$src" checkout --quiet "$TIGR_COMMIT"

make -C "$src" NFLAGS="-arch=sm_${BENCH_CUDA_ARCH}" make1 make2 bfs sssp
echo "Tigr: $src/bfs $src/sssp"
