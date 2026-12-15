#!/bin/bash
# Fetches the GAP Benchmark Suite (CPU reference implementations, OpenMP) at the pinned commit and builds bfs and sssp.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../config.sh"

: "${GAP_CXX:=g++}"

src=$BENCH_DEPS/gapbs
if [[ ! -d $src/.git ]]; then
  mkdir -p "$BENCH_DEPS"
  git clone "$GAP_REPO" "$src"
fi
git -C "$src" fetch --quiet origin
git -C "$src" checkout --quiet "$GAP_COMMIT"

make -C "$src" CXX="$GAP_CXX" bfs sssp
echo "GAP: $src/bfs $src/sssp"
