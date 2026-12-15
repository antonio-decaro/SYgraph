#!/bin/bash
# Fetches ADDS (asynchronous dynamic delta-stepping SSSP, Wang et al., PPoPP'21), as shipped with MLMQ, and builds its
# integer-weight version for the benchmark GPU. Needs the Boost headers (BOOST_INCLUDE, default /usr/include).
# One patch (patches/adds/): ADDS appends its average time to a hard-coded /workspace/... file and crashes when that
# directory does not exist; the patch skips that file when it cannot be opened. The algorithm is unchanged.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../config.sh"

: "${BOOST_INCLUDE:=/usr/include}"

src=$BENCH_DEPS/mlmq
if [[ ! -d $src/.git ]]; then
  mkdir -p "$BENCH_DEPS"
  git clone "$ADDS_REPO" "$src"
fi
git -C "$src" fetch --quiet origin
git -C "$src" checkout --quiet --force "$ADDS_COMMIT"
git -C "$src" apply "$BENCH_DIR/patches/adds/optional-result-file.patch"

dir=$src/ADDS/ads_int
(cd "$dir" && nvcc kernel.cu support.cu csr_graph.cu -I"$BOOST_INCLUDE" -O3 \
  -gencode=arch=compute_${BENCH_CUDA_ARCH},code=sm_${BENCH_CUDA_ARCH} -rdc=true -lcudadevrt -Xptxas -O3 \
  -lcuda -lcudart -o sssp-bench)
echo "ADDS: $dir/sssp-bench"
