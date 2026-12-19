#!/bin/bash
# Fig. 3 of the SC'27 paper: s-connected components of the hyperedges, by the four strategies.
#
#   clique   not expressible: the clique expansion loses hyperedge identity, so no row is run (status n/a)
#   star     materialise the s-line graph (two passes of the s-overlap operator), then graph CC (examples/s_line/s_line_cc)
#   spla     overlap matrix C = H^T H with cuSPARSE SpGEMM, threshold >= s, GPU union-find (spla_scc.cu)
#   native   SYgraph's HypergraphSCC: s-overlap operator + lock-free union-find, no s-line graph (examples/s_line --algo scc)
#
# Every run is one process under gpu_mem.py. STRAT_RUNS runs (median), 3 when the first run takes more than a minute,
# 1 when it takes more than five. The component counts of every strategy must match the native ones.
# Writes $SCC_OUT/raw.csv and env.txt. See README.md.
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
source "$HERE/../../config.sh"

: "${STRAT_HYPERGRAPHS:=/data/adecaro/hypergraphs}"
: "${STRAT_INPUTS:=coauth-MAG-History coauth-DBLP com-friendster com-orkut livejournal web orkut-group}"
: "${SCC_S:=2 4}"
: "${SCC_STRATEGIES:=native star spla}" # native first: its counts validate the others
: "${STRAT_RUNS:=5}"
: "${SCC_TIMEOUT:=1200}"
: "${STRAT_BUILD:=$BENCH_WORK/sc27-strategies/build}"
: "${SCC_OUT:=$BENCH_WORK/sc27-strategies/results/scc-$(date +%Y%m%d-%H%M)-$(hostname -s)}"
: "${SCC_NATIVE_ARGS:=--pool-fraction 0.1}" # s-overlap partition pools: 10% of the device memory (default 40%)
: "${STRAT_WAIT_IDLE:=1}"
: "${SYGRAPH_BIN:=$STRAT_BUILD/sygraph/bin}"
: "${SYGRAPH_CXX:=icpx}"
PYTHON=${PYTHON:-python3}
TOOLS=$STRAT_BUILD/tools
mkdir -p "$TOOLS" "$SCC_OUT/logs"
RAW=$SCC_OUT/raw.csv

log() { echo "[$(date +%H:%M:%S)] $*" >&2; }

build() {
  [[ $HERE/spla_scc.cu -nt $TOOLS/spla_scc ]] && {
    log "building spla_scc"
    nvcc -O3 -std=c++17 -arch=sm_$BENCH_CUDA_ARCH "$HERE/spla_scc.cu" -lcusparse -o "$TOOLS/spla_scc" || exit 1
  }
  local t
  for t in s_line s_line_cc; do
    if [[ ! -x $SYGRAPH_BIN/$t ]]; then
      log "building the SYgraph examples in $STRAT_BUILD/sygraph"
      cmake -S "$SYGRAPH_ROOT" -B "$STRAT_BUILD/sygraph" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$SYGRAPH_CXX" \
        -DARCH=nvidia_gpu_sm_$BENCH_CUDA_ARCH -DSYGRAPH_BUILD_EXAMPLES=ON -DSYGRAPH_BUILD_TESTS=OFF >/dev/null || exit 1
      cmake --build "$STRAT_BUILD/sygraph" -j "$(nproc)" --target s_line s_line_cc || exit 1
      break
    fi
  done
}

input_file() {
  local f=$STRAT_HYPERGRAPHS/$1.hgr
  [[ -f $f ]] || f=$STRAT_HYPERGRAPHS/$1.bin
  [[ -f $f ]] && echo "$f"
}

wait_idle() {
  [[ $STRAT_WAIT_IDLE == 1 ]] || return 0
  local said=0
  while nvidia-smi -i "$BENCH_GPU" --query-compute-apps=pid --format=csv,noheader | grep -q .; do
    ((said)) || log "GPU busy, waiting"
    said=1
    sleep 30
  done
}

command_for() {
  local strategy=$1 g=$2 s=$3 check=$4 f c=()
  f=$(input_file "$g")
  case $strategy in
    native) c=("$SYGRAPH_BIN/s_line" "$f" -s "$s" --algo scc $SCC_NATIVE_ARGS) ;;
    star) c=("$SYGRAPH_BIN/s_line_cc" "$f" -s "$s") ;;
    spla) c=("$TOOLS/spla_scc" "$f" -s "$s") ;;
  esac
  ((check)) && [[ $strategy != star ]] && c+=(-c)
  echo "${c[@]}"
}

# Hyperedge count of an input (for the projected sizes), from the program output.
hyperedges() { grep -oP '[0-9]+(?= hyperedges)' <<<"$1" | head -1; }

record() { echo "$1,$2,$3,$4,$5,$6,$7,$8,$9,${10}" >>"$RAW"; }

declare -A REFERENCE=() # input/s -> "components nontrivial" of the native run

run_config() {
  local strategy=$1 g=$2 s=$3 algo="scc-s$3"
  local logf=$SCC_OUT/logs/$strategy-s$s-$g.log runs=$STRAT_RUNS r=0
  while ((r < runs)); do
    wait_idle
    local cmd out code ms mem comps nontriv status projected="" m
    # The host checks of -c are quadratic in the worst case: only on the first run of the two small inputs.
    cmd=$(command_for "$strategy" "$g" "$s" $((r == 0 && ${SCC_CHECK:-1} == 1)) )
    [[ $g == coauth-* ]] || cmd=$(command_for "$strategy" "$g" "$s" 0)
    echo "## run $r: $cmd" >>"$logf"
    out=$($PYTHON "$HERE/gpu_mem.py" --gpu "$BENCH_GPU" --timeout "$SCC_TIMEOUT" -- $cmd 2>&1)
    echo "$out" >>"$logf"
    code=$(grep -oP 'GPU_MEM .*exit=\K-?[0-9]+' <<<"$out" | tail -1)
    mem=$(grep -oP 'peak_process_mb=\K[0-9.]+' <<<"$out" | tail -1)
    ms=$(grep -oP '(Total Host Time|Algorithm Time|Median time): \K[0-9.]+' <<<"$out" | tail -1)
    comps=$(grep -oP 's-components: \K[0-9]+' <<<"$out" | tail -1)
    nontriv=$(grep -oP 'non-trivial: \K[0-9]+' <<<"$out" | tail -1)
    m=$(hyperedges "$out")
    if [[ $code == 124 ]]; then
      status=timeout
    elif [[ $code == 3 ]] || grep -qiE 'out of (device )?memory|OUT_OF_DEVICE_MEMORY|bad_alloc|^OOM' <<<"$out"; then
      status=oom
      local pe pn
      pe=$(grep -oP 'Projected s-line edges: \K[0-9]+' <<<"$out" | tail -1)
      pn=$(grep -oP 'Projected C nnz: \K[0-9]+' <<<"$out" | tail -1)
      # star: symmetric CSR of the s-line graph (offsets + 2 x (index + value) per edge); spla: C as CSR (index + value)
      [[ -n $pe ]] && projected=$($PYTHON -c "print(round((4 * ($m + 1) + 16 * $pe) / 2**20, 1))")
      [[ -n $pn ]] && projected=$($PYTHON -c "print(round((4 * ($m + 1) + 8 * $pn) / 2**20, 1))")
    elif [[ $code != 0 || -z $ms ]]; then
      grep -q 'Validation: \[.*\(FAIL\|Fail\)' <<<"$out" && status=invalid || status=error
    else
      status=ok
      local ref=${REFERENCE[$g/$s]:-}
      if [[ -z $ref ]]; then
        REFERENCE[$g/$s]="$comps $nontriv"
      elif [[ $ref != "$comps $nontriv" ]]; then
        status=invalid
      fi
    fi
    [[ $status == ok ]] || ms=""
    record "$strategy" "$algo" "$g" "$r" "$ms" "$mem" "$status" "$comps" "$nontriv" "$projected"
    log "$strategy/$algo/$g run $r: ${ms:--} ms, ${mem:--} MB, $status, components ${comps:--}/${nontriv:--}"
    [[ $status == ok ]] || return # failures are deterministic: one row is enough
    if ((r == 0)); then
      if (($(printf '%.0f' "$ms") > 300000)); then
        runs=1
      elif (($(printf '%.0f' "$ms") > 60000)); then
        runs=$((runs < 3 ? runs : 3))
      fi
    fi
    ((r++))
  done
}

write_env() {
  {
    echo "date: $(date -u +%FT%TZ)"
    echo "host: $(hostname)"
    nvidia-smi -i "$BENCH_GPU" --query-gpu=name,memory.total,driver_version --format=csv,noheader
    nvcc --version | tail -1
    $SYGRAPH_CXX --version 2>/dev/null | head -1
    echo "sygraph: $(git -C "$SYGRAPH_ROOT" describe --always --dirty) ($(git -C "$SYGRAPH_ROOT" rev-parse --abbrev-ref HEAD))"
    echo "inputs: $STRAT_INPUTS"
    echo "native args: $SCC_NATIVE_ARGS"
    echo "s: $SCC_S; strategies: clique (n/a) $SCC_STRATEGIES; runs: $STRAT_RUNS (3 above 1 min, 1 above 5 min); timeout: ${SCC_TIMEOUT}s"
  } >"$SCC_OUT/env.txt"
}

main() {
  build
  write_env
  [[ -f $RAW ]] || echo "strategy,algorithm,input,run,time_ms,peak_mem_mb,status,components,nontrivial,projected_mb" >"$RAW"
  local g s st
  for s in $SCC_S; do
    for g in $STRAT_INPUTS; do
      if [[ -z $(input_file "$g") ]]; then
        log "$g: not found, skipped"
        continue
      fi
      record clique "scc-s$s" "$g" 0 "" "" n/a "" "" ""
      for st in $SCC_STRATEGIES; do run_config "$st" "$g" "$s"; done
    done
  done
  log "done: $RAW"
}

main "$@"
