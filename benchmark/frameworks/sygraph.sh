#!/bin/bash
# SYgraph adapter: runs the example executables built by setup/sygraph.sh, one process per source or run.
# Time = "Total Host Time" printed by the examples (wall clock around run(), queue drained on both sides).

: "${SYGRAPH_BIN:=$BENCH_DEPS/sygraph/bin}"

sygraph_check() {
  [[ -x $SYGRAPH_BIN/bfs ]] || { echo "SYgraph examples not found in $SYGRAPH_BIN: run setup/sygraph.sh" >&2; return 1; }
}

sygraph_supports() { [[ " bfs sssp bc cc pr kcore tc " == *" $1 "* ]]; }

sygraph_version() { git -C "$SYGRAPH_ROOT" describe --always --dirty; }

sygraph_args() {
  case $1 in
    bfs) echo "$SYGRAPH_BFS_ARGS" ;;
    pr) echo "--damping $BENCH_PR_DAMPING --epsilon $BENCH_PR_EPSILON --max-iter $BENCH_PR_MAX_ITER $SYGRAPH_PR_ARGS" ;;
    kcore) echo "$SYGRAPH_KCORE_ARGS" ;;
  esac
}

sygraph_run() {
  local algo=$1 graph=$2 log=$3
  local bin; bin=$(bench_graph_bin "$graph")
  local extra; extra=$(sygraph_args "$algo")
  local runs=() source run
  if bench_has_source "$algo"; then
    for source in $(bench_sources "$graph"); do runs+=("$source:0"); done
  else
    for ((run = 0; run < BENCH_RUNS; run++)); do runs+=("-1:$run"); done
  fi
  for entry in "${runs[@]}"; do
    source=${entry%%:*} run=${entry##*:}
    local src_arg=()
    [[ $source -ge 0 ]] && src_arg=(-s "$source")
    if bench_exec "$log" "$SYGRAPH_BIN/$algo" -b "$bin" "${src_arg[@]}" $extra; then
      local ms; ms=$(grep -oP 'Total Host Time: \K[0-9.]+' <<<"$BENCH_OUT" | tail -1)
      bench_record sygraph "$algo" "$graph" "$source" "$run" "$ms" "${ms:+ok}"
    else
      bench_record sygraph "$algo" "$graph" "$source" "$run" "" "$BENCH_STATUS"
    fi
  done
}
