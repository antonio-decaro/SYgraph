#!/bin/bash
# Tigr adapter: runs the bfs and sssp built by setup/tigr.sh on a text edge list of the graph (tools/bin2formats.py),
# one process per source. Time = "Processing finished in" printed by Tigr: a host timer around its iteration loop,
# with the graph (and Tigr's virtual-node transformation) already on the GPU.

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
      local ms; ms=$(grep -oP 'Processing finished in \K[0-9.eE+-]+' <<<"$BENCH_OUT" | tail -1)
      bench_record tigr "$algo" "$graph" "$source" 0 "$ms" "${ms:+ok}"
    else
      bench_record tigr "$algo" "$graph" "$source" 0 "" "$BENCH_STATUS"
    fi
  done
}
