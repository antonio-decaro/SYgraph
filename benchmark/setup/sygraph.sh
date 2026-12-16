#!/bin/bash
# Builds the SYgraph examples of this checkout for the benchmark GPU (AOT, release mode).
# SYGRAPH_CXX selects the SYCL compiler, SYGRAPH_SYCL_ARCH the AOT target, SYGRAPH_CMAKE_ARGS adds CMake options.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../config.sh"

: "${SYGRAPH_CXX:=icpx}"
: "${SYGRAPH_SYCL_ARCH:=nvidia_gpu_sm_${BENCH_CUDA_ARCH}}"
: "${SYGRAPH_CMAKE_ARGS:=}"

build=$BENCH_DEPS/sygraph
cmake -S "$SYGRAPH_ROOT" -B "$build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="$SYGRAPH_CXX" \
  -DSYGRAPH_BUILD_EXAMPLES=ON \
  -DARCH="$SYGRAPH_SYCL_ARCH" \
  $SYGRAPH_CMAKE_ARGS
cmake --build "$build" --parallel "$(nproc)" --target bfs sssp bc cc pr kcore tc
echo "SYgraph examples: $build/bin"
