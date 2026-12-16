#!/bin/bash
# Tigr adapter: runs the bfs and sssp built by setup/tigr.sh on a text edge list of the graph (tools/bin2formats.py),
# one process per source. Time = Tigr's virtual-node transformation of the graph ("Transformation finished in", printed
# by patches/tigr/) plus "Processing finished in", a host timer around its iteration loop. The transformation is
# counted because it is Tigr's preprocessing, which runs again for every graph it traverses; the upload of the
# transformed graph to the GPU is not counted, as the upload of the graph is not for the other frameworks.

: "${TIGR_BIN:=$BENCH_DEPS/tigr}"

tigr_check() {
  [[ -x $TIGR_BIN/bfs ]] || { echo "Tigr not found in $TIGR_BIN: run setup/tigr.sh" >&2; return 1; }
}

tigr_supports() { [[ " bfs sssp " == *" $1 "* ]]; }

tigr_version() { git -C "$BENCH_DEPS/tigr" rev-parse --short HEAD; }

tigr_run() {
  local algo=$1 graph=$2 log=$3
  local edges; edges=$(bench_converted "$graph" tigr wel) || {
    bench_record tigr "$algo" "$graph" -1 0 "" error
    return 1
  }
  local source
  for source in $(bench_sources "$graph"); do
    if bench_exec "$log" "$TIGR_BIN/$algo" --input "$edges" --source "$source"; then
      local transform process ms=""
      transform=$(grep -oP 'Transformation finished in \K[0-9.eE+-]+' <<<"$BENCH_OUT" | tail -1)
      process=$(grep -oP 'Processing finished in \K[0-9.eE+-]+' <<<"$BENCH_OUT" | tail -1)
      [[ -n $transform && -n $process ]] && ms=$(awk -v a="$transform" -v b="$process" 'BEGIN {printf "%.3f", a + b}')
      bench_record tigr "$algo" "$graph" "$source" 0 "$ms" "${ms:+ok}"
    else
      bench_record tigr "$algo" "$graph" "$source" 0 "" "$BENCH_STATUS"
    fi
  done
}
