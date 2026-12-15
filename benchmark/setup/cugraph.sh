#!/bin/bash
# Creates a Python environment with RAPIDS cuGraph (pip wheels from pypi.nvidia.com) at the pinned version.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../config.sh"

: "${CUGRAPH_BASE_PYTHON:=python3}"

venv=$BENCH_DEPS/cugraph-venv
[[ -x $venv/bin/python ]] || "$CUGRAPH_BASE_PYTHON" -m venv "$venv"
"$venv/bin/pip" install --upgrade pip
"$venv/bin/pip" install --extra-index-url=https://pypi.nvidia.com \
  "cugraph-${CUGRAPH_CUDA}==${CUGRAPH_VERSION}" "cupy-cuda${CUGRAPH_CUDA#cu}x" pandas matplotlib
"$venv/bin/python" -c 'import pylibcugraph, cupy; print("pylibcugraph", pylibcugraph.__version__, "on", cupy.cuda.runtime.getDeviceProperties(0)["name"].decode())'
