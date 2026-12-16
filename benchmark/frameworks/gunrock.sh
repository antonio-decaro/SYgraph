#!/bin/bash
# Gunrock adapter: runs the Gunrock example executables built by setup/gunrock.sh on the Matrix Market copy of the
# graph. bfs/sssp/bc/pr run every source (or repetition) in one process and report the GPU time of each run through
# --export_metrics; kcore and tc run once per process and print "GPU Elapsed Time". Gunrock has no connected
# components example. PageRank uses the damping (0.85) and tolerance (1e-6) hard-coded in the Gunrock example.

: "${GUNROCK_BIN:=$BENCH_DEPS/gunrock/build/bin}"

gunrock_check() {
  [[ -x $GUNROCK_BIN/bfs ]] || { echo "Gunrock not found in $GUNROCK_BIN: run setup/gunrock.sh" >&2; return 1; }
}

gunrock_supports() { [[ " bfs sssp bc pr kcore tc " == *" $1 "* ]]; }

gunrock_version() { git -C "$BENCH_DEPS/gunrock" rev-parse --short HEAD; }

gunrock_run() {
  local algo=$1 graph=$2 log=$3
  # Triangle counting accepts only a symmetric matrix.
  local mtx; mtx=$(bench_mtx "$graph" "$([[ $algo == tc ]] && echo symmetric)") || {
    bench_record gunrock "$algo" "$graph" -1 0 "" error
    return 1
  }
  local json_dir; json_dir=$(dirname "$log")
  local json_file; json_file="$(basename "$log" .log).json"

  case $algo in
    bfs | sssp | bc | pr)
      local sources=() args=()
      if bench_has_source "$algo"; then
        sources=($(bench_sources "$graph"))
        # The first source is repeated as an untimed warm-up run.
        local list; list=$(IFS=,; echo "${sources[0]},${sources[*]}")
        args=(--src "$list")
      else
        args=(-n "$((BENCH_RUNS + 1))")
      fi
      rm -f "$json_dir/$json_file"
      if bench_exec "$log" "$GUNROCK_BIN/$algo" --market "$mtx" "${args[@]}" \
        --export_metrics --json_dir "$json_dir" --json_file "$json_file"; then
        local times=($(python3 -I -c 'import json,sys; print(*json.load(open(sys.argv[1]))["process_times"][1:])' \
          "$json_dir/$json_file"))
        local i
        for ((i = 0; i < ${#times[@]}; i++)); do
          if bench_has_source "$algo"; then
            bench_record gunrock "$algo" "$graph" "${sources[$i]}" 0 "${times[$i]}" ok
          else
            bench_record gunrock "$algo" "$graph" -1 "$i" "${times[$i]}" ok
          fi
        done
      else
        bench_record gunrock "$algo" "$graph" -1 0 "" "$BENCH_STATUS"
      fi
      ;;
    kcore | tc)
      local run cmd=("$GUNROCK_BIN/$algo")
      [[ $algo == tc ]] && cmd+=(--market "$mtx" --reduce) || cmd+=("$mtx")
      for ((run = 0; run < BENCH_RUNS; run++)); do
        if bench_exec "$log" "${cmd[@]}"; then
          local ms; ms=$(grep -oP 'GPU Elapsed Time : \K[0-9.eE+-]+' <<<"$BENCH_OUT" | tail -1)
          bench_record gunrock "$algo" "$graph" -1 "$run" "$ms" "${ms:+ok}"
        else
          bench_record gunrock "$algo" "$graph" -1 "$run" "" "$BENCH_STATUS"
        fi
      done
      ;;
  esac
}
