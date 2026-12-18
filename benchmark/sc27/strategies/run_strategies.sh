#!/bin/bash
# Fig. 3 of the SC'27 paper: time and peak GPU memory of four ways to process a hypergraph on the GPU.
#
#   clique   clique expansion, run as a graph by SYgraph's graph algorithms (examples/bfs, examples/pr)
#   star     star (bipartite) expansion, run as a graph by the same graph algorithms
#   spla     sparse linear algebra on the incidence matrix with cuSPARSE (spla_bfs_pr.cu)
#   native   SYgraph's hypergraph algorithms (examples/bfs/hyper_bfs, examples/pr/hyper_pr)
#
# Steps: build the tools, expand every input (hg_expand, CPU only, skipped when the files exist), then run
# strategies x algorithms x inputs, STRAT_RUNS processes each, every one under gpu_mem.py.
# Writes $STRAT_OUT/raw.csv, env.txt, stats/<input>.stats.json and logs/. See README.md.
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
source "$HERE/../../config.sh" # BENCH_GPU, BENCH_TIMEOUT, BENCH_CUDA_ARCH, PageRank settings, BENCH_WORK

: "${STRAT_HYPERGRAPHS:=/data/adecaro/hypergraphs}"           # <input>.hgr or <input>.bin (SYgraph incidence)
: "${STRAT_INPUTS:=coauth-MAG-History coauth-DBLP com-friendster com-orkut livejournal web orkut-group}"
: "${STRAT_STRATEGIES:=clique star spla native}"
: "${STRAT_ALGOS:=bfs pr}"
: "${STRAT_RUNS:=5}"
: "${STRAT_EXPANDED:=$STRAT_HYPERGRAPHS/strategies}"          # star and clique graphs (large: keep them off the checkout)
: "${STRAT_BUILD:=$BENCH_WORK/sc27-strategies/build}"
: "${STRAT_OUT:=$BENCH_WORK/sc27-strategies/results/$(date +%Y%m%d-%H%M)-$(hostname -s)}"
: "${STRAT_GPU_BYTES:=$((32 * 1024 * 1024 * 1024))}"          # V100S: clique expansions larger than this are OOM
: "${STRAT_BFS_ADVANCE:=hybrid}"                              # direction of SYgraph's graph and hypergraph BFS
: "${STRAT_PR_ITERS:=20}"                                     # PageRank runs exactly this many iterations everywhere
: "${STRAT_CHECK_ALGOS:=bfs pr}"                              # algorithms whose first run also runs the program's -c check
: "${STRAT_WAIT_IDLE:=1}"                                     # wait until no other process uses the GPU before each run
: "${SYGRAPH_BIN:=$STRAT_BUILD/sygraph/bin}"
: "${SYGRAPH_CXX:=icpx}"
PYTHON=${PYTHON:-python3}

# BFS source per input. The SC'27 tracker runs hyper_bfs from vertex 0 on all of these inputs.
declare -A STRAT_SOURCES=()
strat_source() { echo "${STRAT_SOURCES[$1]:-0}"; }

TOOLS=$STRAT_BUILD/tools
mkdir -p "$TOOLS" "$STRAT_EXPANDED" "$STRAT_OUT/logs" "$STRAT_OUT/stats"
RAW=$STRAT_OUT/raw.csv

log() { echo "[$(date +%H:%M:%S)] $*" >&2; }

# ---- build -------------------------------------------------------------------------------------------------------------
build() {
  [[ $HERE/hg_expand.cpp -nt $TOOLS/hg_expand ]] && { log "building hg_expand"; g++ -O3 -fopenmp -std=c++17 -o "$TOOLS/hg_expand" "$HERE/hg_expand.cpp" || exit 1; }
  [[ $HERE/spla_bfs_pr.cu -nt $TOOLS/spla_bfs_pr ]] && {
    log "building spla_bfs_pr"
    nvcc -O3 -std=c++17 -arch=sm_$BENCH_CUDA_ARCH "$HERE/spla_bfs_pr.cu" -lcusparse -o "$TOOLS/spla_bfs_pr" || exit 1
  }
  local t
  for t in bfs pr hyper_bfs hyper_pr; do
    if [[ ! -x $SYGRAPH_BIN/$t ]]; then
      log "building the SYgraph examples in $STRAT_BUILD/sygraph"
      cmake -S "$SYGRAPH_ROOT" -B "$STRAT_BUILD/sygraph" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$SYGRAPH_CXX" \
        -DARCH=nvidia_gpu_sm_$BENCH_CUDA_ARCH -DSYGRAPH_BUILD_EXAMPLES=ON -DSYGRAPH_BUILD_TESTS=OFF >/dev/null || exit 1
      cmake --build "$STRAT_BUILD/sygraph" -j "$(nproc)" --target bfs pr hyper_bfs hyper_pr || exit 1
      break
    fi
  done
}

input_file() {
  local f=$STRAT_HYPERGRAPHS/$1.hgr
  [[ -f $f ]] || f=$STRAT_HYPERGRAPHS/$1.bin
  [[ -f $f ]] && echo "$f"
}

stat_field() { $PYTHON -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$1" "$2"; }

# ---- expansion (CPU) ---------------------------------------------------------------------------------------------------
expand() {
  local g=$1 f stats=$STRAT_EXPANDED/$1.stats.json
  f=$(input_file "$g")
  if [[ ! -f $stats || ! -f $STRAT_EXPANDED/$g.star.bin ]]; then
    log "$g: star expansion and clique sizing"
    "$TOOLS/hg_expand" "$f" --stats "$stats" --star "$STRAT_EXPANDED/$g.star.bin" --source "$(strat_source "$g")" \
      --gpu-bytes "$STRAT_GPU_BYTES" 2>"$STRAT_OUT/logs/expand-$g.log" || { log "$g: hg_expand failed"; return 1; }
  fi
  if [[ $(stat_field "$stats" clique_status) == ok && ! -f $STRAT_EXPANDED/$g.clique.bin ]]; then
    log "$g: clique expansion"
    "$TOOLS/hg_expand" "$f" --stats "$stats" --clique "$STRAT_EXPANDED/$g.clique.bin" --source "$(strat_source "$g")" \
      --gpu-bytes "$STRAT_GPU_BYTES" 2>>"$STRAT_OUT/logs/expand-$g.log" || { log "$g: clique expansion failed"; return 1; }
  fi
  cp "$stats" "$STRAT_OUT/stats/"
}

# ---- runs --------------------------------------------------------------------------------------------------------------
gpu_busy() { nvidia-smi -i "$BENCH_GPU" --query-compute-apps=pid --format=csv,noheader | grep -q .; }
wait_idle() {
  [[ $STRAT_WAIT_IDLE == 1 ]] || return 0
  local said=0
  while gpu_busy; do
    ((said)) || log "GPU busy, waiting"
    said=1
    sleep 30
  done
}

# The command of one run; $4 = 1 adds the validation flag.
command_for() {
  local strategy=$1 algo=$2 g=$3 check=$4 src f
  src=$(strat_source "$g")
  f=$(input_file "$g")
  local c=() pr=(--damping "$BENCH_PR_DAMPING" --max-iter "$STRAT_PR_ITERS")
  case $strategy/$algo in
    clique/bfs | star/bfs) c=("$SYGRAPH_BIN/bfs" -b "$STRAT_EXPANDED/$g.$strategy.bin" -s "$src" --advance "$STRAT_BFS_ADVANCE") ;;
    clique/pr | star/pr) c=("$SYGRAPH_BIN/pr" -b "$STRAT_EXPANDED/$g.$strategy.bin" "${pr[@]}" --epsilon 1e-30) ;;
    spla/bfs) c=("$TOOLS/spla_bfs_pr" bfs "$f" -s "$src") ;;
    spla/pr) c=("$TOOLS/spla_bfs_pr" pr "$f" "${pr[@]}" --epsilon 0) ;;
    native/bfs) c=("$SYGRAPH_BIN/hyper_bfs" "$f" -s "$src" --advance "$STRAT_BFS_ADVANCE") ;;
    native/pr) c=("$SYGRAPH_BIN/hyper_pr" "$f" "${pr[@]}" --epsilon 0) ;;
  esac
  ((check)) && c+=(-c)
  echo "${c[@]}"
}

# The BFS of every strategy must reach the same vertices as the host reference in the stats file. On the star
# expansion the graph BFS also reaches the hyperedge nodes.
expected_reached() {
  local strategy=$1 stats=$2
  local v e
  v=$(stat_field "$stats" bfs_reached_vertices)
  e=$(stat_field "$stats" bfs_reached_hyperedges)
  [[ $strategy == star ]] && echo $((v + e)) || echo "$v"
}

record() { echo "$1,$2,$3,$4,$5,$6,$7,$8,$9,${10}" >>"$RAW"; }

run_one() {
  local strategy=$1 algo=$2 g=$3 stats=$STRAT_EXPANDED/$3.stats.json
  local logf=$STRAT_OUT/logs/$strategy-$algo-$g.log projected=""
  # Expansions that cannot be built are reported without running.
  if [[ $strategy == clique || $strategy == star ]]; then
    local st
    st=$(stat_field "$stats" "${strategy}_status")
    if [[ $st != ok ]]; then
      if [[ $strategy == clique ]]; then
        projected=$(stat_field "$stats" clique_csr_bytes)
        [[ $projected == -1* ]] && projected=$(stat_field "$stats" clique_csr_bytes_upper_bound)
      else
        projected=$(stat_field "$stats" star_csr_bytes)
      fi
      projected=$($PYTHON -c "print(round(float('$projected') / 2**20, 1))")
      log "$strategy/$algo/$g: $st (projected CSR $projected MB)"
      for ((r = 0; r < STRAT_RUNS; r++)); do record "$strategy" "$algo" "$g" "$r" "" "" oom "" "" "$projected"; done
      return
    fi
  fi
  for ((r = 0; r < STRAT_RUNS; r++)); do
    wait_idle
    local cmd out status ms mem iters reached
    local check=0
    [[ $r == 0 && " $STRAT_CHECK_ALGOS " == *" $algo "* ]] && check=1
    cmd=$(command_for "$strategy" "$algo" "$g" $check)
    echo "## run $r: $cmd" >>"$logf"
    out=$($PYTHON "$HERE/gpu_mem.py" --gpu "$BENCH_GPU" --timeout "$BENCH_TIMEOUT" -- $cmd 2>&1)
    echo "$out" >>"$logf"
    local code
    code=$(grep -oP 'GPU_MEM .*exit=\K-?[0-9]+' <<<"$out" | tail -1)
    mem=$(grep -oP 'peak_process_mb=\K[0-9.]+' <<<"$out" | tail -1)
    ms=$(grep -oP '(Total Host Time|Algorithm Time): \K[0-9.]+' <<<"$out" | tail -1)
    iters=$(grep -oP '(Iterations|Levels): \K[0-9]+' <<<"$out" | tail -1)
    reached=$(grep -oP '[Rr]eached vertices: \K[0-9]+' <<<"$out" | tail -1)
    if [[ $code == 124 ]]; then
      status=timeout
    elif grep -qiE 'out of (device )?memory|OUT_OF_DEVICE_MEMORY|bad_alloc|cudaErrorMemoryAllocation|error 2 at .*cudaMalloc' <<<"$out"; then
      status=oom
    elif [[ $code != 0 || -z $ms ]]; then
      status=error
    elif grep -qiE 'Validation: \[.*fail' <<<"$out"; then
      status=invalid
    elif [[ $algo == bfs && -n $reached && $reached != $(expected_reached "$strategy" "$stats") ]]; then
      status=invalid
    else
      status=ok
    fi
    [[ $status == ok ]] || ms=""
    record "$strategy" "$algo" "$g" "$r" "$ms" "$mem" "$status" "$iters" "$reached" ""
    log "$strategy/$algo/$g run $r: ${ms:--} ms, ${mem:--} MB, $status"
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
    echo "strategies: $STRAT_STRATEGIES; algorithms: $STRAT_ALGOS; runs: $STRAT_RUNS; timeout: ${BENCH_TIMEOUT}s"
    echo "bfs: advance $STRAT_BFS_ADVANCE; sources: $(for g in $STRAT_INPUTS; do printf '%s=%s ' "$g" "$(strat_source "$g")"; done)"
    echo "pr: damping $BENCH_PR_DAMPING, exactly $STRAT_PR_ITERS iterations"
    echo "gpu bytes for the OOM projection: $STRAT_GPU_BYTES"
  } >"$STRAT_OUT/env.txt"
}

main() {
  build
  write_env
  [[ -f $RAW ]] || echo "strategy,algorithm,input,run,time_ms,peak_mem_mb,status,iterations,reached,projected_mb" >"$RAW"
  local g inputs=()
  for g in $STRAT_INPUTS; do
    if [[ -z $(input_file "$g") ]]; then
      log "$g: not found in $STRAT_HYPERGRAPHS, skipped"
      continue
    fi
    expand "$g" && inputs+=("$g")
  done
  [[ ${STRAT_EXPAND_ONLY:-0} == 1 ]] && exit 0
  local s a
  for g in "${inputs[@]}"; do
    for a in $STRAT_ALGOS; do
      for s in $STRAT_STRATEGIES; do run_one "$s" "$a" "$g"; done
    done
  done
  log "done: $RAW"
}

main "$@"
