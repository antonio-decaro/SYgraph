#!/bin/bash
# GAP Benchmark Suite adapter (CPU baseline): runs bfs and sssp built by setup/gap.sh on GAP's serialized copy of the
# graph (.sg, .wsg with integer weights; tools/bin2formats.py), one process per source with two trials: an untimed
# warm-up and the timed run. Time = GAP's "Trial Time", the kernel alone. OpenMP uses every core it is given
# (OMP_NUM_THREADS), so run GAP on the CPU it should be measured on; the thread count goes into env.txt.
# BFS is GAP's direction-optimizing BFS; SSSP is delta-stepping with GAP_SSSP_DELTA (GAP's default, 1).

: "${GAP_BIN:=$BENCH_DEPS/gapbs}"
: "${GAP_SSSP_DELTA:=1}"

gap_check() {
  [[ -x $GAP_BIN/bfs ]] || { echo "GAP not found in $GAP_BIN: run setup/gap.sh" >&2; return 1; }
}

gap_supports() { [[ " bfs sssp " == *" $1 "* ]]; }

gap_version() {
  local cpu; cpu=$(lscpu | sed -n 's/^Model name: *//p' | head -1)
  echo "$(git -C "$BENCH_DEPS/gapbs" rev-parse --short HEAD), ${OMP_NUM_THREADS:-$(nproc)} threads on $cpu"
}

gap_run() {
  local algo=$1 graph=$2 log=$3
  local ext=sg extra=()
  [[ $algo == sssp ]] && ext=wsg extra=(-d "$GAP_SSSP_DELTA")
  local file; file=$(bench_converted "$graph" gap "$ext") || {
    bench_record gap "$algo" "$graph" -1 0 "" error
    return 1
  }
  local source
  for source in $(bench_sources "$graph"); do
    if bench_exec "$log" "$GAP_BIN/$algo" -f "$file" -r "$source" -n 2 "${extra[@]}"; then
      local s; s=$(grep -oP 'Trial Time: *\K[0-9.]+' <<<"$BENCH_OUT" | tail -1)
      local ms; ms=${s:+$(awk -v s="$s" 'BEGIN {printf "%.3f", s * 1000}')}
      bench_record gap "$algo" "$graph" "$source" 0 "$ms" "${ms:+ok}"
    else
      bench_record gap "$algo" "$graph" "$source" 0 "" "$BENCH_STATUS"
    fi
  done
}
