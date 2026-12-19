#!/bin/bash
# Fig. 3, native hypergraph frameworks on the CPU: Hygra's BFS and NWHypergraph's s-connected components (s = 2) on
# the inputs of run_strategies.sh / run_scc.sh, with time and peak host memory (resident set).
#
#   Hygra        github.com/jshun/ligra (apps/hyper), built with OpenMP. Input: Hygra's binary hypergraph
#                (hg_expand --hygra). HyperBFS gets one line that prints the reached vertices from its first, untimed
#                call, to validate it against the host reference; the timed rounds are unchanged.
#   NWHypergraph github.com/pnnl/NWHypergraph (bench/scc.exe, default loader 14 and CC version 0), built with TBB.
#                Input: its serialized edge list (hygra2nw.cpp, from the Hygra files).
#
# Time: Hygra reports each of -rounds timed calls after one untimed call, input already in memory; for NWHypergraph the
# time is s-line graph construction plus CC (its to_two_graph, create_edgelist_with_squeeze and linegraph_ccv1 timers),
# which is what the GPU strategies of Fig. 3 time. Memory: peak resident set of the process (host_mem.py), input
# included, as the GPU peaks include the input on the device.
#
# Output: $CPU_OUT/{bfs_raw.csv,scc_raw.csv,env.txt,logs/}; the columns match results/v100s/raw.csv and
# results/v100s-scc/raw.csv, strategy "native-cpu".
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
: "${STRAT_HYPERGRAPHS:=/data/adecaro/hypergraphs}"
: "${STRAT_INPUTS:=coauth-MAG-History coauth-DBLP com-friendster com-orkut livejournal web orkut-group}"
: "${CPU_EXT:=$HOME/ext}"                                   # clones and builds of Hygra and NWHypergraph
: "${CPU_DATA:=$STRAT_HYPERGRAPHS}"                         # converted inputs go to $CPU_DATA/{hygra,nwhy}/
: "${CPU_OUT:=$HERE/../../work/sc27-strategies/results/cpu-$(date +%Y%m%d-%H%M)-$(hostname -s)}"
: "${CPU_RUNS:=5}"
: "${CPU_THREADS:=$(nproc)}"
: "${CPU_TIMEOUT:=1800}"
: "${CPU_LIMIT_GB:=160}"                                    # resident set at which a run is killed and recorded as OOM
: "${PYTHON:=python3}"
LIGRA_COMMIT=8763202
NWHY_COMMIT=7352026

[[ -f /opt/intel/oneapi/tbb/latest/env/vars.sh ]] && source /opt/intel/oneapi/tbb/latest/env/vars.sh  # TBB for NWHypergraph
log() { echo "[$(date +%T)] $*"; }
mkdir -p "$CPU_OUT/logs" "$CPU_DATA/hygra" "$CPU_DATA/nwhy" "$CPU_EXT"

# --- build ---------------------------------------------------------------------------------------------------------
if [[ ! -x $CPU_EXT/ligra/apps/hyper/HyperBFS ]]; then
  [[ -d $CPU_EXT/ligra ]] || git clone -q https://github.com/jshun/ligra.git "$CPU_EXT/ligra"
  git -C "$CPU_EXT/ligra" checkout -q $LIGRA_COMMIT
  grep -q "Reached vertices" "$CPU_EXT/ligra/apps/hyper/HyperBFS.C" || python3 - "$CPU_EXT/ligra/apps/hyper/HyperBFS.C" <<'EOF'
import sys
p = sys.argv[1]; s = open(p).read()
s = s.replace("  Frontier.del();\n  free(ParentsV); free(ParentsH); ", """  Frontier.del();
  // Added for validation: reached vertices, printed by the first (untimed) call only.
  static bool printed = false;
  if (!printed) { printed = true; long r = 0; for (long i = 0; i < nv; i++) r += ParentsV[i] != UINT_E_MAX; cout << "Reached vertices: " << r << "/" << nv << endl; }
  free(ParentsV); free(ParentsH); """)
open(p, "w").write(s)
EOF
  (cd "$CPU_EXT/ligra/apps/hyper" && env -u MKLROOT OPENMP=1 make HyperBFS) || exit 1
fi
HYGRA_BFS=$CPU_EXT/ligra/apps/hyper/HyperBFS
if [[ ! -x $CPU_EXT/NWHypergraph/build/bench/scc.exe ]]; then
  [[ -d $CPU_EXT/NWHypergraph ]] || git clone -q https://github.com/pnnl/NWHypergraph.git "$CPU_EXT/NWHypergraph"
  git -C "$CPU_EXT/NWHypergraph" checkout -q $NWHY_COMMIT
  (cd "$CPU_EXT/NWHypergraph" && cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ -DNW_HYPERGRAPH_BUILD_TEST=OFF \
    && cmake --build build -j 16 --target scc.exe) || exit 1
fi
NWHY_SCC=$CPU_EXT/NWHypergraph/build/bench/scc.exe
NWGRAPH_INC=$CPU_EXT/NWHypergraph/build/_deps/nwgr-src/include
mkdir -p "$CPU_EXT/conv"
[[ $HERE/hygra2nw.cpp -nt $CPU_EXT/conv/hygra2nw ]] && { g++ -O2 -std=c++20 -I"$NWGRAPH_INC" -o "$CPU_EXT/conv/hygra2nw" "$HERE/hygra2nw.cpp" -ltbb || exit 1; }
HG_EXPAND=$CPU_EXT/conv/hg_expand
[[ $HERE/hg_expand.cpp -nt $HG_EXPAND ]] && { g++ -O3 -fopenmp -std=c++17 -o "$HG_EXPAND" "$HERE/hg_expand.cpp" || exit 1; }

{
  echo "date: $(date -Is)"; echo "host: $(hostname)"; lscpu | grep -E "Model name|^Socket|Core\(s\)|Thread\(s\)|NUMA node\(s\)"
  free -g | head -2; echo "g++: $(g++ --version | head -1)"; echo "threads: $CPU_THREADS"
  echo "hygra (ligra): $(git -C "$CPU_EXT/ligra" rev-parse --short HEAD)"; echo "nwhypergraph: $(git -C "$CPU_EXT/NWHypergraph" rev-parse --short HEAD)"
  echo "nwgraph: $(git -C "$CPU_EXT/NWHypergraph/build/_deps/nwgr-src" rev-parse --short HEAD 2>/dev/null)"
} >"$CPU_OUT/env.txt"

echo "strategy,algorithm,input,run,time_ms,peak_mem_mb,status,iterations,reached,projected_mb" >"$CPU_OUT/bfs_raw.csv"
echo "strategy,algorithm,input,run,time_ms,peak_mem_mb,status,components,nontrivial,projected_mb" >"$CPU_OUT/scc_raw.csv"

# Waits until no other process keeps the CPU busy (load average below 2), so that runs do not overlap other work.
wait_idle() { while (( $(awk '{print int($1)}' /proc/loadavg) >= 2 )); do sleep 10; done; }

run() { # log, command...: runs under host_mem.py; sets PEAK and CODE
  local out=$1; shift
  "$PYTHON" "$HERE/host_mem.py" --timeout "$CPU_TIMEOUT" --limit-gb "$CPU_LIMIT_GB" -- "$@" >"$out" 2>&1
  CODE=$?
  PEAK=$(grep -oP 'HOST_MEM peak_rss_mb=\K[0-9.]+' "$out")
}

for g in $STRAT_INPUTS; do
  f=$STRAT_HYPERGRAPHS/$g.bin; [[ -f $f ]] || f=$STRAT_HYPERGRAPHS/$g.hgr
  [[ -f $f ]] || { log "$g: missing, skipped"; continue; }
  hy=$CPU_DATA/hygra/$g nw=$CPU_DATA/nwhy/$g.nw stats=$CPU_OUT/logs/stats-$g.json
  [[ -f $hy.hadj && -f $stats ]] || "$HG_EXPAND" "$f" --stats "$stats" --hygra "$hy" --max-count-work 0 2>"$CPU_OUT/logs/expand-$g.log" || { log "$g: conversion failed"; continue; }
  [[ -f $nw ]] || "$CPU_EXT/conv/hygra2nw" "$hy" "$nw" >"$CPU_OUT/logs/hygra2nw-$g.log" 2>&1 || { log "$g: NW conversion failed"; continue; }
  expect=$("$PYTHON" -c "import json,sys; print(json.load(open(sys.argv[1]))['bfs_reached_vertices'])" "$stats")

  # BFS: one process, CPU_RUNS timed rounds after the untimed call.
  wait_idle
  l=$CPU_OUT/logs/hygra-bfs-$g.log
  OMP_NUM_THREADS=$CPU_THREADS run "$l" "$HYGRA_BFS" -s -b -rounds "$CPU_RUNS" -r 0 "$hy"
  reached=$(grep -oP 'Reached vertices: \K[0-9]+' "$l")
  status=ok; [[ $CODE == 137 ]] && status=oom; [[ $CODE == 124 ]] && status=timeout; [[ $CODE != 0 && $status == ok ]] && status=error
  [[ $status == ok && $reached != "$expect" ]] && { status=wrong; log "$g: Hygra BFS reached $reached, expected $expect"; }
  i=0
  for t in $(grep -oP 'Running time : \K[0-9.e-]+' "$l"); do
    echo "native-cpu,bfs,$g,$i,$(awk -v t="$t" 'BEGIN{printf "%.4f", t*1000}'),$PEAK,$status,,$reached," >>"$CPU_OUT/bfs_raw.csv"
    log "native-cpu/bfs/$g run $i: $(awk -v t="$t" 'BEGIN{printf "%.3f", t*1000}') ms, $PEAK MB, $status"
    i=$((i + 1))
  done
  (( i == 0 )) && echo "native-cpu,bfs,$g,0,,$PEAK,$status,,," >>"$CPU_OUT/bfs_raw.csv"

  # s-connected components, s = 2: one process per run (the s-line graph is built once per process).
  runs=$CPU_RUNS
  for ((r = 0; r < runs; r++)); do
    wait_idle
    l=$CPU_OUT/logs/nwhy-scc-s2-$g-$r.log
    run "$l" "$NWHY_SCC" -f "$nw" -s 2 "$CPU_THREADS"
    status=ok; [[ $CODE == 137 ]] && status=oom; [[ $CODE == 124 ]] && status=timeout; [[ $CODE != 0 && $status == ok ]] && status=error
    ms=$(grep -oP '# \[ (to_two_graph\w*|create_edgelist\w*|linegraph_ccv1) \]: \K[0-9.]+' "$l" | awk '{s += $1} END {if (NR) printf "%.4f", s}')
    nontrivial=$(grep -oP '^\K[0-9]+(?= non-singleton components found)' "$l" | head -1)
    [[ $status == ok && -z $ms ]] && status=error
    [[ $status != ok ]] && ms=""  # partial timers of a killed run are not a time
    echo "native-cpu,scc-s2,$g,$r,$ms,$PEAK,$status,,$nontrivial," >>"$CPU_OUT/scc_raw.csv"
    log "native-cpu/scc-s2/$g run $r: ${ms:-?} ms, $PEAK MB, $status, $nontrivial non-trivial"
    [[ $status != ok ]] && break
    # Long runs are repeated fewer times, as in run_scc.sh.
    if ((r == 0)); then
      sec=${ms%.*}; sec=$((${sec:-0} / 1000))
      ((sec > 300)) && runs=1 || { ((sec > 60)) && runs=3; }
    fi
  done
done
log "done: $CPU_OUT"
