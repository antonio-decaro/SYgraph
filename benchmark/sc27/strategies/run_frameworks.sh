#!/bin/bash
# Fig. 3 (v2): BFS (s = 1) and s-BFS (s = 2) on the four large inputs, every strategy run by several frameworks, on the
# GPU and on the CPU. Time is split into conversion (from the incidence in memory to what the BFS runs on, upload
# included; file reading excluded) and compute (the BFS); memory is the peak device memory for GPU runs (gpu_mem.py) and
# the peak resident set for CPU runs (host_mem.py, killed above CPU_LIMIT_GB). See README.md, section "Fig. 3 (v2)".
#
#   strategy  framework     device  s = 1 (BFS from vertex 0)          s = 2 (s-BFS from hyperedge 0)
#   clique    sygraph, gunrock, cugraph (gpu), gapbs, ligra (cpu): BFS on the clique expansion when it fits (small
#             inputs; otherwise one oom row per framework with the hg_expand projection)                 s = 2: n/a
#   star      sygraph       gpu     bfs on the star expansion          s_line_cc --algo bfs (s-line graph built on GPU)
#   star      gunrock       gpu     gunrock_bfs (graph built on the host, uploaded)
#   star      cugraph       gpu     graph_export + cugraph_bfs.py (pylibcugraph)
#   star      gapbs, ligra  cpu     gapbs_bfs, ligra_bfs (graph built on the host)
#   spla      cusparse      gpu     spla_bfs_pr bfs (SpMV pair)        spla_scc --bfs (SpGEMM H^T H, then BFS)
#   spla      graphblas     cpu     grb_bfs (masked vxm)               grb_bfs (mxm + select, LAGraph BFS)
#   native    sygraph       gpu     hyper_bfs                          s_line --algo sbfs
#   native    hygra         cpu     HyperBFS                           (no s-BFS)
#   native    nwhypergraph  cpu     hybfs.exe (top-down hyperBFS)      sbfs.exe (s-line graph, then BFS)
#
# Writes $FW_OUT/raw.csv, env.txt, logs/. Every reached count is checked: s = 1 against hg_expand's host BFS (vertices,
# or vertices + hyperedges on the star expansion), s = 2 against the native GPU run.
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
source "$HERE/../../config.sh"

: "${STRAT_HYPERGRAPHS:=/data/adecaro/hypergraphs}"
: "${STRAT_EXPANDED:=$STRAT_HYPERGRAPHS/strategies}"
: "${FW_INPUTS:=com-orkut livejournal web orkut-group}"
: "${FW_S:=1 2}"
: "${FW_ONLY:=}" # optional filter: space-separated strategy/framework pairs, e.g. "star/gapbs spla/graphblas"
: "${FW_RUNS:=5}"           # timed BFS runs inside one process (drivers), or processes for single-shot programs
: "${FW_PROC_RUNS:=3}"      # processes for single-shot programs (1 when the first takes more than five minutes)
: "${FW_TIMEOUT:=1800}"
: "${CPU_LIMIT_GB:=160}"
: "${HOST_GRAPH_GB:=150}"   # host graph budget of the CPU drivers
: "${GPU_GRAPH_GB:=28}"     # graph budget of the GPU drivers built on the host (Gunrock, cuGraph)
: "${FW_STRAT_BUILD:=$BENCH_WORK/sc27-strategies/build}"
: "${SYGRAPH_BIN:=$FW_STRAT_BUILD/sygraph/bin}"
: "${FRAMEWORKS:=$HOME/frameworks}"
: "${CPU_EXT:=$HOME/ext}"
: "${CUGRAPH_PY:=$FRAMEWORKS/cugraph-venv/bin/python}"
: "${SHM:=/dev/shm}"
: "${FW_OUT:=$BENCH_WORK/sc27-strategies/results/fw-$(date +%Y%m%d-%H%M)-$(hostname -s)}"
: "${SLINE_NATIVE_ARGS:=--pool-fraction 0.1}"
PYTHON=${PYTHON:-/usr/bin/python3} # needs pynvml (gpu_mem.py)
TOOLS=$FW_STRAT_BUILD/tools
GRB=$FRAMEWORKS/install
mkdir -p "$TOOLS" "$FW_OUT/logs"
RAW=$FW_OUT/raw.csv
[[ -f /opt/intel/oneapi/tbb/latest/env/vars.sh ]] && source /opt/intel/oneapi/tbb/latest/env/vars.sh

log() { echo "[$(date +%H:%M:%S)] $*" >&2; }

build() {
  local gr=$FRAMEWORKS/gunrock rsp
  rsp=$gr/build/examples/algorithms/bfs/CMakeFiles/bfs.dir/includes_CUDA.rsp
  [[ $HERE/gapbs_bfs.cc -nt $TOOLS/gapbs_bfs || $HERE/host_graph.hpp -nt $TOOLS/gapbs_bfs ]] &&
    { g++ -O3 -std=c++17 -fopenmp -I"$FRAMEWORKS/gapbs/src" "$HERE/gapbs_bfs.cc" -o "$TOOLS/gapbs_bfs" || exit 1; }
  [[ $HERE/ligra_bfs.C -nt $TOOLS/ligra_bfs || $HERE/host_graph.hpp -nt $TOOLS/ligra_bfs ]] &&
    { g++ -O3 -std=c++17 -fopenmp -DOPENMP -DLONG -I"$CPU_EXT/ligra/ligra" "$HERE/ligra_bfs.C" -o "$TOOLS/ligra_bfs" || exit 1; }
  [[ $HERE/graph_export.cpp -nt $TOOLS/graph_export || $HERE/host_graph.hpp -nt $TOOLS/graph_export ]] &&
    { g++ -O3 -std=c++17 -fopenmp "$HERE/graph_export.cpp" -o "$TOOLS/graph_export" || exit 1; }
  [[ $HERE/grb_bfs.cpp -nt $TOOLS/grb_bfs || $HERE/host_graph.hpp -nt $TOOLS/grb_bfs ]] &&
    { g++ -O3 -std=c++17 -fopenmp -I"$GRB/include" -I"$GRB/include/suitesparse" "$HERE/grb_bfs.cpp" -o "$TOOLS/grb_bfs" \
      -L"$GRB/lib" -Wl,-rpath,"$GRB/lib" -llagraph -lgraphblas || exit 1; }
  [[ $HERE/gunrock_bfs.cu -nt $TOOLS/gunrock_bfs || $HERE/host_graph.hpp -nt $TOOLS/gunrock_bfs ]] &&
    { nvcc -O3 -DNDEBUG -std=c++17 -arch=sm_$BENCH_CUDA_ARCH --expt-extended-lambda --expt-relaxed-constexpr -Xcompiler -fopenmp \
      -DESSENTIALS_BACKEND=\"NVIDIA\" -DESSENTIALS_COLLECT_METRICS=0 -DHIP_BACKEND=1 -DSM_TARGET=$BENCH_CUDA_ARCH \
      -D__HIP_PLATFORM_NVIDIA__ --options-file "$rsp" --diag-suppress=177,550,20014 "$HERE/gunrock_bfs.cu" \
      -o "$TOOLS/gunrock_bfs" -lgomp || exit 1; }
  local t
  for t in spla_bfs_pr spla_scc; do
    [[ $HERE/$t.cu -nt $TOOLS/$t ]] && { nvcc -O3 -std=c++17 -arch=sm_$BENCH_CUDA_ARCH "$HERE/$t.cu" -lcusparse -o "$TOOLS/$t" || exit 1; }
  done
  for t in bfs hyper_bfs s_line s_line_cc; do [[ -x $SYGRAPH_BIN/$t ]] || { log "missing $SYGRAPH_BIN/$t (build the SYgraph examples)"; exit 1; }; done
  [[ -x $CPU_EXT/ligra/apps/hyper/HyperBFS && -x $CPU_EXT/NWHypergraph/build/bench/sbfs.exe ]] || { log "missing Hygra or NWHypergraph sbfs.exe"; exit 1; }
}

input_file() {
  local f=$STRAT_HYPERGRAPHS/$1.bin
  [[ -f $f ]] || f=$STRAT_HYPERGRAPHS/$1.hgr
  [[ -f $f ]] && echo "$f"
}

stat_of() { $PYTHON -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$STRAT_EXPANDED/$1.stats.json" "$2"; }

wait_gpu_idle() {
  while nvidia-smi -i "$BENCH_GPU" --query-compute-apps=pid --format=csv,noheader | grep -q .; do sleep 30; done
}

# record strategy framework device algorithm input run conversion_ms compute_ms peak_mem_mb status reached projected_mb
record() {
  local IFS=,
  echo "$*" >>"$RAW"
}

num() { grep -oP "$1\K[0-9.]+" <<<"$2" | tail -1; }

# Runs one process: run_one <device gpu|cpu> <log> cmd... ; sets OUT CODE PEAK
run_one() {
  local dev=$1 logf=$2
  shift 2
  echo "## $*" >>"$logf"
  if [[ $dev == gpu ]]; then
    wait_gpu_idle
    OUT=$($PYTHON "$HERE/gpu_mem.py" --gpu "$BENCH_GPU" --timeout "$FW_TIMEOUT" -- "$@" 2>&1)
    CODE=$(grep -oP 'GPU_MEM .*exit=\K-?[0-9]+' <<<"$OUT" | tail -1)
    PEAK=$(grep -oP 'peak_process_mb=\K[0-9.]+' <<<"$OUT" | tail -1)
  else
    OUT=$($PYTHON "$HERE/host_mem.py" --timeout "$FW_TIMEOUT" --limit-gb "$CPU_LIMIT_GB" -- "$@" 2>&1)
    CODE=$(grep -oP 'HOST_MEM .*exit=\K-?[0-9]+' <<<"$OUT" | tail -1)
    PEAK=$(grep -oP 'peak_rss_mb=\K[0-9.]+' <<<"$OUT" | tail -1)
  fi
  echo "$OUT" >>"$logf"
}

status_of() { # exit code and output -> ok|oom|timeout|error
  if [[ $CODE == 124 ]]; then
    echo timeout
  elif [[ $CODE == 3 || $CODE == 137 ]] || grep -qiE '^OOM|out of (device )?memory|bad_alloc|OUT_OF_DEVICE_MEMORY|cudaErrorMemoryAllocation' <<<"$OUT"; then
    echo oom
  elif [[ $CODE != 0 ]]; then
    echo error
  else
    echo ok
  fi
}

declare -A SBFS_SOURCES=([coauth-DBLP]=22 [coauth-MAG-History]=618)
declare -A EXPECT=() # input/s/kind -> reached count; kind: v (vertices), vh (vertices + hyperedges), h (hyperedges)
declare -A HOSTBUILD=() # input/s -> host graph build time (ms) of graph_export, added to SYgraph's star conversion

check_reached() { # input s kind reached -> ok|invalid (s = 2 takes the first count as the reference)
  local key=$1/$2/$3
  [[ -z $4 ]] && { echo invalid; return; }
  if [[ -z ${EXPECT[$key]:-} ]]; then
    EXPECT[$key]=$4
    echo ok
  elif [[ ${EXPECT[$key]} == "$4" ]]; then
    echo ok
  else
    echo invalid
  fi
}

selected() { [[ -z $FW_ONLY ]] || [[ " $FW_ONLY " == *" $1/$2 "* ]]; }

# config <strategy> <framework> <device> <s> <input> <kind> <single-shot 0|1> cmd...
# The command prints "Conversion Time", "Compute Time" (or the program's own time lines) and a reached count.
config() {
  local strategy=$1 fw=$2 dev=$3 s=$4 g=$5 kind=$6 single=$7
  shift 7
  selected "$strategy" "$fw" || return 0
  local algo=bfs runs=1 r=0
  ((s > 1)) && algo=sbfs-s$s
  ((single)) && runs=$FW_PROC_RUNS
  local logf=$FW_OUT/logs/$strategy-$fw-$algo-$g.log
  while ((r < runs)); do
    run_one "$dev" "$logf" "$@"
    local st conv comp reached projected="" pe
    st=$(status_of)
    conv=$(num 'Conversion Time: ' "$OUT")
    comp=$(num 'Compute Time: ' "$OUT")
    case $strategy/$fw/$s in
      clique/sygraph/1) comp=$(num 'Total Host Time: ' "$OUT")
        [[ -n $conv && -n ${CLIQUE_BUILD:-} ]] && conv=$($PYTHON -c "print(round($conv + $CLIQUE_BUILD, 3))") ;;
      clique/cugraph/1) local upc; upc=$(num 'Upload Time: ' "$OUT")
        [[ -n $upc && -n ${CLIQUE_BUILD:-} ]] && conv=$($PYTHON -c "print(round($upc + $CLIQUE_BUILD, 3))") ;;
      star/sygraph/1) comp=$(num 'Total Host Time: ' "$OUT")
        [[ -n $conv && -n ${HOSTBUILD[$g/1]:-} ]] && conv=$($PYTHON -c "print(round($conv + ${HOSTBUILD[$g/1]}, 3))") ;;
      spla/cusparse/1) comp=$(num 'Algorithm Time: ' "$OUT") ;;
      native/sygraph/1) comp=$(num 'Median Host Time: ' "$OUT") ;;
      native/sygraph/*) comp=$(num 'Median time: ' "$OUT") ;;
      native/hygra/*) comp=$(grep -oP 'Running time : \K[0-9.e-]+' <<<"$OUT" | sort -g | awk '{a[NR]=$1} END {if (NR) printf "%.4f", a[int((NR+1)/2)]*1000}') ;;
      native/nwhypergraph/*)
        conv=$(grep -oP '# \[ (to_two_graph\w*|create_edgelist\w*|build adjacency) \]: \K[0-9.]+' <<<"$OUT" | awk '{s += $1} END {if (NR) printf "%.3f", s}')
        comp=$(grep -A1 -P '^File\s+Version' <<<"$OUT" | tail -1 | awk '{if (NF >= 6) printf "%.4f", $(NF-1)*1000}') ;;
      star/cugraph/*) local up; up=$(num 'Upload Time: ' "$OUT")
        [[ -n $up && -n ${HOSTBUILD[$g/$s]:-} ]] && conv=$($PYTHON -c "print(round($up + ${HOSTBUILD[$g/$s]}, 3))") ;;
    esac
    case $strategy/$fw/$s in
      native/sygraph/1) reached=$(num 'reached vertices: ' "$OUT") ;;
      spla/cusparse/1) reached=$(num 'reached vertices: ' "$OUT") ;;
      native/hygra/*) reached=$(num 'Reached vertices: ' "$OUT") ;;
      star/sygraph/1 | clique/sygraph/1) reached=$(grep -oP 'Reached vertices: \K[0-9]+' <<<"$OUT" | tail -1) ;;
      native/nwhypergraph/*) reached=$(grep -oP '^Reached: \K[0-9]+' <<<"$OUT" | tail -1) ;;
      *) reached=$(grep -oP '(^Reached: |reached hyperedges: )\K[0-9]+' <<<"$OUT" | tail -1) ;;
    esac
    if [[ $st == oom ]]; then
      pe=$(num 'Projected s-line edges: ' "$OUT")
      [[ -n $pe ]] && projected=$($PYTHON -c "print(round((8 * $(stat_of "$g" hyperedges) + 8 * $pe) / 2**20, 1))")
      pe=$(num 'Projected C nnz: ' "$OUT")
      [[ -n $pe ]] && projected=$($PYTHON -c "print(round((4 * $(stat_of "$g" hyperedges) + 8 * $pe) / 2**20, 1))")
    fi
    [[ $st == ok && -z $comp ]] && st=error
    [[ $st == ok ]] && st=$(check_reached "$g" "$s" "$kind" "$reached")
    [[ $st == ok ]] || { conv=""; comp=""; }
    record "$strategy" "$fw" "$dev" "$algo" "$g" "$r" "${conv:-}" "${comp:-}" "${PEAK:-}" "$st" "${reached:-}" "$projected"
    log "$strategy/$fw/$dev/$algo/$g run $r: conv ${conv:--} ms, compute ${comp:--} ms, ${PEAK:--} MB, $st, reached ${reached:--}"
    [[ $st == ok ]] || return 0
    if ((r == 0 && single)); then
      local tot
      tot=$($PYTHON -c "print(int(${conv:-0} + ${comp:-0}))")
      ((tot > 300000)) && runs=1
    fi
    ((r++))
  done
}

# A graph the size check already rules out is recorded without running (the drivers would reach the same verdict after
# their count pass): budget in GB, directed edges, rows.
too_large() { $PYTHON -c "import sys; b, e, r = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); sys.exit(0 if 4 * e + 8 * (r + 1) > b * 2**30 else 1)" "$@"; }

skip_oom() { # strategy fw dev s g undirected_edges
  selected "$1" "$2" || return 0
  local algo=bfs
  (($4 > 1)) && algo=sbfs-s$4
  local projected
  projected=$($PYTHON -c "print(round((8 * $(stat_of "$5" hyperedges) + 8 * $6) / 2**20, 1))")
  record "$1" "$2" "$3" "$algo" "$5" 0 "" "" "" oom "" "$projected"
  log "$1/$2/$3/$algo/$5: s-line graph of $6 edges over the budget, recorded as oom ($projected MB)"
}

write_env() {
  {
    echo "date: $(date -u +%FT%TZ)"
    echo "host: $(hostname)"
    lscpu | grep -E "Model name|^Socket|Core\(s\)|Thread\(s\)"
    free -g | head -2
    nvidia-smi -i "$BENCH_GPU" --query-gpu=name,memory.total,driver_version --format=csv,noheader
    nvcc --version | tail -1
    echo "g++: $(g++ --version | head -1)"
    echo "sygraph: $(git -C "$SYGRAPH_ROOT" describe --always --dirty) ($(git -C "$SYGRAPH_ROOT" rev-parse --abbrev-ref HEAD))"
    echo "gunrock: $(git -C "$FRAMEWORKS/gunrock" rev-parse --short HEAD)"
    echo "gapbs: $(git -C "$FRAMEWORKS/gapbs" rev-parse --short HEAD)"
    echo "ligra/hygra: $(git -C "$CPU_EXT/ligra" rev-parse --short HEAD)"
    echo "nwhypergraph: $(git -C "$CPU_EXT/NWHypergraph" rev-parse --short HEAD) (+ sbfs.exe: -r in the usage, reached count printed)"
    echo "graphblas: $(grep -oP 'Version: \K.*' "$GRB/lib/pkgconfig/GraphBLAS.pc"), lagraph: $(grep -oP 'Version: \K.*' "$GRB/lib/pkgconfig/LAGraph.pc")"
    echo "cugraph: $($CUGRAPH_PY -c 'import pylibcugraph; print(pylibcugraph.__version__)' 2>/dev/null)"
    echo "inputs: $FW_INPUTS; s: $FW_S; runs: $FW_RUNS in-process, $FW_PROC_RUNS processes for single-shot programs"
    echo "timeout: ${FW_TIMEOUT}s; host limit: ${CPU_LIMIT_GB} GB; graph budgets: host ${HOST_GRAPH_GB} GB, GPU (host-built) ${GPU_GRAPH_GB} GB"
    echo "threads: $(nproc) (OpenMP/TBB default)"
  } >"$FW_OUT/env.txt"
}

run_input() {
  local g=$1 s=$2 f
  f=$(input_file "$g")
  local nv nh
  nv=$(stat_of "$g" bfs_reached_vertices)
  nh=$(stat_of "$g" bfs_reached_hyperedges)
  if ((s == 1)); then
    EXPECT[$g/1/v]=$nv
    EXPECT[$g/1/vh]=$((nv + nh))
    local cl
    # exact deduplicated size when hg_expand counted it (-1: too expensive to count), otherwise the upper bound
    cl=$($PYTHON -c "import json,sys; d = json.load(open(sys.argv[1])); b = d.get('clique_csr_bytes', -1); print(round((b if b > 0 else d['clique_csr_bytes_upper_bound']) / 2**20, 1))" "$STRAT_EXPANDED/$g.stats.json")
    local src=0 r=$FW_RUNS
    if [[ $(stat_of "$g" clique_status) == ok ]]; then
      # the clique expansion fits (small inputs): the graph frameworks run on it, as on the star expansion
      run_one cpu "$FW_OUT/logs/export-clique-$g.log" "$TOOLS/graph_export" "$f" "$SHM/sc27-$g-clique" -s 1 --clique --max-gb "$GPU_GRAPH_GB"
      HOSTBUILD[$g/clique]=$(num 'Conversion Time: ' "$OUT")
      CLIQUE_BUILD=${HOSTBUILD[$g/clique]} config clique sygraph gpu 1 "$g" v 1 "$SYGRAPH_BIN/bfs" -b "$STRAT_EXPANDED/$g.clique.bin" -s $src --advance hybrid
      config clique gunrock gpu 1 "$g" v 0 "$TOOLS/gunrock_bfs" "$f" -s 1 --clique --source $src -r "$r"
      CLIQUE_BUILD=${HOSTBUILD[$g/clique]} config clique cugraph gpu 1 "$g" v 0 "$CUGRAPH_PY" "$HERE/cugraph_bfs.py" "$SHM/sc27-$g-clique" --source $src -r "$r"
      rm -f "$SHM/sc27-$g-clique".*
      config clique gapbs cpu 1 "$g" v 0 "$TOOLS/gapbs_bfs" "$f" -s 1 --clique --source $src -r "$r"
      config clique ligra cpu 1 "$g" v 0 "$TOOLS/ligra_bfs" "$f" -s 1 --clique --source $src -r "$r"
    else
      # not built: larger than both memories; one oom row per framework, with the projected size
      local fw dev
      for fw in sygraph/gpu gunrock/gpu cugraph/gpu gapbs/cpu ligra/cpu; do
        selected clique "${fw%/*}" && record clique "${fw%/*}" "${fw#*/}" bfs "$g" 0 "" "" "" oom "" "$cl"
      done
    fi
    config native sygraph gpu 1 "$g" v 0 "$SYGRAPH_BIN/hyper_bfs" "$f" -s $src --advance hybrid -r "$r"
    # host star build, timed once by graph_export (also the input of cuGraph)
    run_one cpu "$FW_OUT/logs/export-s1-$g.log" "$TOOLS/graph_export" "$f" "$SHM/sc27-$g-s1" -s 1 --max-gb "$GPU_GRAPH_GB"
    HOSTBUILD[$g/1]=$(num 'Conversion Time: ' "$OUT")
    config star sygraph gpu 1 "$g" vh 1 "$SYGRAPH_BIN/bfs" -b "$STRAT_EXPANDED/$g.star.bin" -s $src --advance hybrid
    config star gunrock gpu 1 "$g" vh 0 "$TOOLS/gunrock_bfs" "$f" -s 1 --source $src -r "$r"
    config star cugraph gpu 1 "$g" vh 0 "$CUGRAPH_PY" "$HERE/cugraph_bfs.py" "$SHM/sc27-$g-s1" --source $src -r "$r"
    rm -f "$SHM/sc27-$g-s1".*
    config spla cusparse gpu 1 "$g" v 1 "$TOOLS/spla_bfs_pr" bfs "$f" -s $src
    config native hygra cpu 1 "$g" v 0 env OMP_NUM_THREADS="$(nproc)" "$CPU_EXT/ligra/apps/hyper/HyperBFS" -s -b -rounds "$r" -r $src "$STRAT_HYPERGRAPHS/hygra/$g"
    # hybfs.exe starts from a hyperedge: --node picks the first one incident to vertex $src (patch); -B 64: one frontier
    # bin per thread (the default 32 bins crash with 64 threads)
    config native nwhypergraph cpu 1 "$g" v 0 "$CPU_EXT/NWHypergraph/build/bench/hybfs.exe" -f "$STRAT_HYPERGRAPHS/nwhy/$g.nw" --node $src -B "$(nproc)" -n "$r" "$(nproc)"
    config star gapbs cpu 1 "$g" vh 0 "$TOOLS/gapbs_bfs" "$f" -s 1 --source $src -r "$r"
    config star ligra cpu 1 "$g" vh 0 "$TOOLS/ligra_bfs" "$f" -s 1 --source $src -r "$r"
    config spla graphblas cpu 1 "$g" vh 0 "$TOOLS/grb_bfs" "$f" -s 1 --source $src -r "$r"
  else
    # s-BFS source: the smallest hyperedge id of the largest s = 2 component (s_line --algo scc prints it): hyperedge 0
    # on the four large inputs, 22 on coauth-DBLP.
    local src=${SBFS_SOURCES[$g]:-0} r=$FW_RUNS e m
    selected clique - && { record clique - gpu "sbfs-s$s" "$g" 0 "" "" "" n/a "" ""; record clique - cpu "sbfs-s$s" "$g" 0 "" "" "" n/a "" ""; }
    config native sygraph gpu "$s" "$g" h 0 "$SYGRAPH_BIN/s_line" "$f" -s "$s" --algo sbfs --source $src -r "$r" $SLINE_NATIVE_ARGS
    # s-line graph size (undirected edges), counted on the GPU, decides which host-built graphs fit their budget
    run_one gpu "$FW_OUT/logs/count-s$s-$g.log" "$SYGRAPH_BIN/s_line" "$f" -s "$s" --algo count $SLINE_NATIVE_ARGS
    e=$(num 's-line edges: ' "$OUT")
    m=$(stat_of "$g" hyperedges)
    log "$g: $e s-line edges (s = $s)"
    config star sygraph gpu "$s" "$g" h 1 "$SYGRAPH_BIN/s_line_cc" "$f" -s "$s" --algo bfs --source $src
    if [[ -n $e ]] && too_large "$GPU_GRAPH_GB" $((2 * e)) "$m"; then
      skip_oom star gunrock gpu "$s" "$g" "$e"
      skip_oom star cugraph gpu "$s" "$g" "$e"
    else
      config star gunrock gpu "$s" "$g" h 0 "$TOOLS/gunrock_bfs" "$f" -s "$s" --source $src -r "$r"
      if selected star cugraph; then
        run_one cpu "$FW_OUT/logs/export-s$s-$g.log" "$TOOLS/graph_export" "$f" "$SHM/sc27-$g-s$s" -s "$s" --max-gb "$GPU_GRAPH_GB"
        HOSTBUILD[$g/$s]=$(num 'Conversion Time: ' "$OUT")
        config star cugraph gpu "$s" "$g" h 0 "$CUGRAPH_PY" "$HERE/cugraph_bfs.py" "$SHM/sc27-$g-s$s" --source $src -r "$r"
        rm -f "$SHM/sc27-$g-s$s".*
      fi
    fi
    config spla cusparse gpu "$s" "$g" h 1 "$TOOLS/spla_scc" "$f" -s "$s" --bfs $src
    if [[ -n $e ]] && too_large "$HOST_GRAPH_GB" $((2 * e)) "$m"; then
      skip_oom star gapbs cpu "$s" "$g" "$e"
      skip_oom star ligra cpu "$s" "$g" "$e"
    else
      config star gapbs cpu "$s" "$g" h 0 "$TOOLS/gapbs_bfs" "$f" -s "$s" --source $src -r "$r" --max-gb "$HOST_GRAPH_GB"
      config star ligra cpu "$s" "$g" h 0 "$TOOLS/ligra_bfs" "$f" -s "$s" --source $src -r "$r" --max-gb "$HOST_GRAPH_GB"
    fi
    config spla graphblas cpu "$s" "$g" h 0 "$TOOLS/grb_bfs" "$f" -s "$s" --source $src -r "$r"
    config native nwhypergraph cpu "$s" "$g" h 0 "$CPU_EXT/NWHypergraph/build/bench/sbfs.exe" -f "$STRAT_HYPERGRAPHS/nwhy/$g.nw" -s "$s" -r $src -n "$r" "$(nproc)"
  fi
}

main() {
  build
  write_env
  [[ -f $RAW ]] || echo "strategy,framework,device,algorithm,input,run,conversion_ms,compute_ms,peak_mem_mb,status,reached,projected_mb" >"$RAW"
  local s g
  for s in $FW_S; do
    for g in $FW_INPUTS; do
      [[ -n $(input_file "$g") ]] || { log "$g: not found, skipped"; continue; }
      run_input "$g" "$s"
    done
  done
  log "done: $RAW"
}

main "$@"
