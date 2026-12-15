#!/bin/bash
# ADDS adapter: runs the SSSP built by setup/adds.sh on a Galois .gr copy of the graph (tools/bin2formats.py), one
# process per source. ADDS runs every source 8 times and prints "Measured time for sample" for each, a CUDA-event timer
# around its delta estimation and the SSSP itself, with the graph already on the GPU. The first sample is a warm-up;
# the time recorded is the median of the other seven.
# ADDS occasionally hangs (its persistent kernel never terminates; the same source completes when run again). A run is
# therefore given ADDS_TIMEOUT seconds and retried up to ADDS_ATTEMPTS times; every hang is reported in the log.

: "${ADDS_BIN:=$BENCH_DEPS/mlmq/ADDS/ads_int/sssp-bench}"
: "${ADDS_TIMEOUT:=120}"
: "${ADDS_ATTEMPTS:=3}"

adds_check() {
  [[ -x $ADDS_BIN ]] || { echo "ADDS not found at $ADDS_BIN: run setup/adds.sh" >&2; return 1; }
}

adds_supports() { [[ $1 == sssp ]]; }

adds_version() { git -C "$BENCH_DEPS/mlmq" rev-parse --short HEAD; }

adds_run() {
  local algo=$1 graph=$2 log=$3
  local gr; gr=$(bench_converted "$graph" gr gr) || {
    bench_record adds "$algo" "$graph" -1 0 "" error
    return 1
  }
  local source
  for source in $(bench_sources "$graph"); do
    local attempt
    for ((attempt = 1; attempt <= ADDS_ATTEMPTS; attempt++)); do
      BENCH_TIMEOUT=$ADDS_TIMEOUT bench_exec "$log" "$ADDS_BIN" -s "$source" "$gr" && break
      echo "# ADDS attempt $attempt on source $source: $BENCH_STATUS" >>"$log"
      [[ $BENCH_STATUS == timeout ]] || break
    done
    if [[ $BENCH_STATUS == ok ]]; then
      local ms; ms=$(grep -oP 'Measured time for sample = \K[0-9.]+' <<<"$BENCH_OUT" | tail -n +2 |
        sort -g | awk '{t[NR] = $1 * 1000} END {if (NR) printf "%.3f", NR % 2 ? t[(NR + 1) / 2] : (t[NR / 2] + t[NR / 2 + 1]) / 2}')
      bench_record adds "$algo" "$graph" "$source" 0 "$ms" "${ms:+ok}"
    else
      bench_record adds "$algo" "$graph" "$source" 0 "" "$BENCH_STATUS"
    fi
  done
}
