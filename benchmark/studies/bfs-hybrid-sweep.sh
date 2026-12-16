#!/bin/bash
# Sweeps the alpha and beta thresholds of SYgraph's hybrid (direction-optimizing) BFS, with push-only and pull-only
# BFS as references, on the graphs and sources of config.sh. One process per run, like run.sh; the time is the
# example's "Total Host Time". Writes <output>/hybrid.csv and logs/sygraph-hybrid/<graph>.log, which
# tools/docs_perf.py reads for the hybrid BFS section of the Performance page.
#
# Usage: studies/bfs-hybrid-sweep.sh [-g "hollywood-2009 soc-orkut"] [-o results_dir]
# Grid and sources: HYBRID_ALPHAS, HYBRID_BETAS, HYBRID_NUM_SOURCES (first sources of each graph in config.sh).
set -uo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/../config.sh"

# alpha: switch from push to pull when the frontier's out-edges exceed (unexplored edges) / alpha.
# beta: switch back to push when the frontier holds fewer than n / beta vertices and is shrinking.
# The grid contains the bfs example's defaults (alpha 15, beta 24).
: "${HYBRID_ALPHAS:=1 2 5 10 15 20 30 40}"
: "${HYBRID_BETAS:=1 5 10 24 100 1000 10000 100000}"
: "${HYBRID_NUM_SOURCES:=5}"
: "${SYGRAPH_BIN:=$BENCH_DEPS/sygraph/bin}"

OUT=""
while [[ $# -gt 0 ]]; do
  case $1 in
    -g | --graphs) BENCH_GRAPHS=$2; shift 2 ;;
    -o | --output) OUT=$2; shift 2 ;;
    -h | --help) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

[[ -x $SYGRAPH_BIN/bfs ]] || { echo "SYgraph examples not found in $SYGRAPH_BIN: run setup/sygraph.sh" >&2; exit 1; }
OUT=${OUT:-$BENCH_RESULTS/$(date +%Y%m%d-%H%M%S)-$(hostname -s)-hybrid}
mkdir -p "$OUT/logs/sygraph-hybrid"
CSV=$OUT/hybrid.csv
[[ -f $CSV ]] || echo "graph,source,mode,alpha,beta,time_ms,iterations,pull_steps,status" >"$CSV"
{
  echo "date: $(date -Is)"
  echo "host: $(hostname)"
  echo "gpu: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader -i "$BENCH_GPU" 2>/dev/null)"
  echo "sygraph version: $(git -C "$SYGRAPH_ROOT" describe --always --dirty)"
  echo "hybrid sweep: alphas='$HYBRID_ALPHAS' betas='$HYBRID_BETAS' sources per graph: $HYBRID_NUM_SOURCES"
} >>"$OUT/env.txt"

# Runs one BFS and appends its row. Usage: run_bfs <graph> <source> <mode> [alpha beta]
run_bfs() {
  local graph=$1 source=$2 mode=$3 alpha=${4:-} beta=${5:-}
  local log=$OUT/logs/sygraph-hybrid/$graph.log
  local args=(-b "$(bench_graph_bin "$graph")" -s "$source" --advance "$mode")
  [[ $mode == hybrid ]] && args+=(--alpha "$alpha" --beta "$beta")
  echo "\$ bfs ${args[*]}" >>"$log"
  local out status
  out=$(timeout "$BENCH_TIMEOUT" "$SYGRAPH_BIN/bfs" "${args[@]}" 2>&1)
  case $? in
    0) status=ok ;;
    124) status=timeout ;;
    *) status=error ;;
  esac
  echo "$out" >>"$log"
  local ms iters pulls
  ms=$(grep -oP 'Total Host Time: \K[0-9.]+' <<<"$out" | tail -1)
  iters=$(grep -oP 'Iterations: \K[0-9]+' <<<"$out" | tail -1)
  pulls=$(grep -oP 'Pull steps: \K[0-9]+' <<<"$out" | tail -1)
  [[ $mode == push ]] && pulls=0
  [[ $mode == pull ]] && pulls=$iters
  [[ $status == ok && -z $ms ]] && status=error
  echo "$graph,$source,$mode,$alpha,$beta,$ms,$iters,$pulls,$status" >>"$CSV"
  [[ $status == ok ]] && printf '.' || printf '!'
}

for graph in $BENCH_GRAPHS; do
  if [[ ! -f $(bench_graph_bin "$graph") ]]; then
    echo "Missing graph $(bench_graph_bin "$graph"), skipped" >&2
    continue
  fi
  sources=$(BENCH_NUM_SOURCES=$HYBRID_NUM_SOURCES bench_sources "$graph") || continue
  printf '%-20s ' "$graph"
  for source in $sources; do
    run_bfs "$graph" "$source" push
    run_bfs "$graph" "$source" pull
    for alpha in $HYBRID_ALPHAS; do
      for beta in $HYBRID_BETAS; do
        run_bfs "$graph" "$source" hybrid "$alpha" "$beta"
      done
    done
  done
  echo
done

echo "Results: $CSV"
echo "Performance page: tools/docs_perf.py <benchmark results> [<datasets>] --hybrid $OUT"
