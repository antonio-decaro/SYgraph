#!/bin/bash
# cuGraph adapter: frameworks/cugraph_run.py in the Python environment created by setup/cugraph.sh.
# One process per (algorithm, graph); the graph is built once and every source or repetition is timed in it.

: "${CUGRAPH_PYTHON:=$BENCH_DEPS/cugraph-venv/bin/python}"

cugraph_check() {
  [[ -x $CUGRAPH_PYTHON ]] || { echo "cuGraph environment not found: run setup/cugraph.sh" >&2; return 1; }
}

cugraph_supports() { [[ " bfs sssp bc cc pr kcore tc " == *" $1 "* ]]; }

cugraph_version() { "$CUGRAPH_PYTHON" -c 'import pylibcugraph; print(pylibcugraph.__version__)'; }

cugraph_run() {
  local algo=$1 graph=$2 log=$3
  local args=()
  if bench_has_source "$algo"; then
    args=(--sources $(bench_sources "$graph"))
  else
    args=(--runs "$BENCH_RUNS")
  fi
  [[ $algo == pr ]] && args+=(--damping "$BENCH_PR_DAMPING" --epsilon "$BENCH_PR_EPSILON" --max-iter "$BENCH_PR_MAX_ITER")
  if bench_exec "$log" "$CUGRAPH_PYTHON" "$BENCH_DIR/frameworks/cugraph_run.py" "$algo" "$(bench_graph_bin "$graph")" "${args[@]}"; then
    local line
    while IFS=, read -r source run ms; do
      bench_record cugraph "$algo" "$graph" "$source" "$run" "$ms" ok
    done < <(grep -E '^-?[0-9]+,[0-9]+,[0-9.]+$' <<<"$BENCH_OUT")
  else
    bench_record cugraph "$algo" "$graph" -1 0 "" "$BENCH_STATUS"
  fi
}
