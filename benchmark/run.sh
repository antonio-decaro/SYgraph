#!/bin/bash
# Runs the comparison benchmark: every framework x graph x algorithm in config.sh, one CSV row per timed run.
#
# Usage: ./run.sh [-f "sygraph gunrock cugraph"] [-a "bfs sssp"] [-g "roadNet-CA"] [-o results_dir]
# Then:  tools/summarize.py <results_dir>
set -uo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/config.sh"

OUT=""
while [[ $# -gt 0 ]]; do
  case $1 in
    -f | --frameworks) BENCH_FRAMEWORKS=$2; shift 2 ;;
    -a | --algos) BENCH_ALGOS=$2; shift 2 ;;
    -g | --graphs) BENCH_GRAPHS=$2; shift 2 ;;
    -o | --output) OUT=$2; shift 2 ;;
    -h | --help) sed -n '2,5p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

OUT=${OUT:-$BENCH_RESULTS/$(date +%Y%m%d-%H%M%S)-$(hostname -s)}
mkdir -p "$OUT/logs"
CSV=$OUT/raw.csv
[[ -f $CSV ]] || echo "framework,algorithm,graph,source,run,time_ms,status" >"$CSV"

# Runs a command with the configured timeout, appending its output to a log.
# Sets BENCH_OUT (stdout) and BENCH_STATUS (ok, timeout or error).
bench_exec() {
  local log=$1; shift
  echo "\$ $*" >>"$log"
  BENCH_OUT=$(timeout "$BENCH_TIMEOUT" "$@" 2>>"$log")
  local code=$?
  echo "$BENCH_OUT" >>"$log"
  case $code in
    0) BENCH_STATUS=ok ;;
    124) BENCH_STATUS=timeout ;;
    *) BENCH_STATUS=error ;;
  esac
  [[ $code -eq 0 ]]
}

bench_record() {
  local status=${7:-error}
  echo "$1,$2,$3,$4,$5,$6,$status" >>"$CSV"
  [[ $status == ok ]] && printf '.' || printf '!'
}

# Matrix Market copy of a graph, converted once and cached in BENCH_CONVERTED.
# With a second argument "symmetric", the lower triangle of a symmetric graph as a symmetric matrix.
bench_mtx() {
  local suffix="" flags=()
  [[ ${2:-} == symmetric ]] && suffix=.sym flags=(--symmetric)
  local mtx=$BENCH_CONVERTED/$1$suffix.mtx
  if [[ ! -f $mtx ]]; then
    mkdir -p "$BENCH_CONVERTED"
    echo -n " (converting $1 to Matrix Market${suffix:+, symmetric})" >&2
    "$BENCH_PYTHON" "$BENCH_DIR/tools/bin2mtx.py" "${flags[@]}" "$(bench_graph_bin "$1")" "$mtx" || return 1
  fi
  echo "$mtx"
}

# Copy of a graph in another framework's format (tools/bin2formats.py), converted once and cached in BENCH_CONVERTED.
# Usage: bench_converted <graph> <format> <extension>, e.g. bench_converted roadNet-CA gap wsg
bench_converted() {
  local file=$BENCH_CONVERTED/$1.$3
  if [[ ! -f $file ]]; then
    mkdir -p "$BENCH_CONVERTED"
    echo -n " (converting $1 to .$3)" >&2
    "$BENCH_PYTHON" "$BENCH_DIR/tools/bin2formats.py" "$2" "$(bench_graph_bin "$1")" "$file" || return 1
  fi
  echo "$file"
}

# Python with numpy and pandas, for the conversion and the summary. The cuGraph environment has both.
: "${BENCH_PYTHON:=$BENCH_DEPS/cugraph-venv/bin/python}"
[[ -x $BENCH_PYTHON ]] || BENCH_PYTHON=python3

# Environment, for the record.
{
  echo "date: $(date -Is)"
  echo "host: $(hostname)"
  echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader -i "$BENCH_GPU" 2>/dev/null)"
  echo "cuda: $(nvcc --version 2>/dev/null | grep -o 'release [0-9.]*')"
  echo "frameworks: $BENCH_FRAMEWORKS"
  echo "algorithms: $BENCH_ALGOS"
  echo "graphs: $BENCH_GRAPHS"
  echo "sources per graph: $BENCH_NUM_SOURCES, runs: $BENCH_RUNS, timeout: ${BENCH_TIMEOUT}s"
  echo "pagerank: damping=$BENCH_PR_DAMPING epsilon=$BENCH_PR_EPSILON max_iter=$BENCH_PR_MAX_ITER"
  echo "sygraph args: bfs='$SYGRAPH_BFS_ARGS' pr='$SYGRAPH_PR_ARGS' kcore='$SYGRAPH_KCORE_ARGS'"
} >>"$OUT/env.txt"

for fw in $BENCH_FRAMEWORKS; do
  source "$BENCH_DIR/frameworks/$fw.sh"
  if ! "${fw}_check"; then
    echo "Skipping $fw"
    continue
  fi
  echo "$fw version: $("${fw}_version" 2>/dev/null)" >>"$OUT/env.txt"
  for graph in $BENCH_GRAPHS; do
    if [[ ! -f $(bench_graph_bin "$graph") ]]; then
      echo "Missing graph $(bench_graph_bin "$graph"), skipped" >&2
      continue
    fi
    for algo in $BENCH_ALGOS; do
      "${fw}_supports" "$algo" || continue
      if bench_has_source "$algo" && ! bench_sources "$graph" >/dev/null; then continue; fi
      mkdir -p "$OUT/logs/$fw/$algo"
      printf '%-8s %-6s %-20s ' "$fw" "$algo" "$graph"
      "${fw}_run" "$algo" "$graph" "$OUT/logs/$fw/$algo/$graph.log"
      echo
    done
  done
done

echo "Results: $CSV"
echo "Summary: $BENCH_PYTHON $BENCH_DIR/tools/summarize.py $OUT"
