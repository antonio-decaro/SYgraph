#!/bin/bash
# Prepares every framework listed in BENCH_FRAMEWORKS.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../config.sh"
for fw in $BENCH_FRAMEWORKS; do
  echo "== $fw"
  "$BENCH_DIR/setup/$fw.sh"
done
