#!/bin/bash
# Fetches Tigr at the pinned commit and builds its bfs and sssp for the benchmark GPU, with the CUDA architecture flag
# of its Makefile overridden. One patch (patches/tigr/): times the virtual-node transformation of the graph, which Tigr
# builds on the host before every run, and prints it as "Transformation finished in". The algorithm is unchanged.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../config.sh"

src=$BENCH_DEPS/tigr
if [[ ! -d $src/.git ]]; then
  mkdir -p "$BENCH_DEPS"
  git clone "$TIGR_REPO" "$src"
fi
git -C "$src" fetch --quiet origin
git -C "$src" checkout --quiet --force "$TIGR_COMMIT"
git -C "$src" apply "$BENCH_DIR/patches/tigr/time-transformation.patch"

make -C "$src" NFLAGS="-arch=sm_${BENCH_CUDA_ARCH}" make1 make2 bfs sssp
echo "Tigr: $src/bfs $src/sssp"
