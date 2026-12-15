#!/bin/bash
# Fetches Gunrock at the pinned commit and builds the examples used by the benchmark.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../config.sh"

src=$BENCH_DEPS/gunrock
if [[ ! -d $src/.git ]]; then
  mkdir -p "$BENCH_DEPS"
  git clone "$GUNROCK_REPO" "$src"
fi
git -C "$src" fetch --quiet origin
git -C "$src" checkout --quiet "$GUNROCK_COMMIT"

cmake -S "$src" -B "$src/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DESSENTIALS_NVIDIA_BACKEND=ON \
  -DESSENTIALS_AMD_BACKEND=OFF \
  -DCMAKE_CUDA_ARCHITECTURES="$BENCH_CUDA_ARCH"
cmake --build "$src/build" --parallel "$(nproc)" --target bfs sssp bc pr kcore tc
echo "Gunrock examples: $src/build/bin"
