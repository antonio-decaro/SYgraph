#!/bin/bash
# Shared configuration of the comparison benchmark. Sourced by run.sh and by the setup scripts.
# Every variable can be overridden from the environment, e.g. BENCH_GRAPHS="roadNet-CA hollywood-2009" ./run.sh

BENCH_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
SYGRAPH_ROOT=$(cd -- "$BENCH_DIR/.." &>/dev/null && pwd)

# Input graphs: SYgraph binary CSR files, one per directory: $BENCH_DATASETS/<graph>/<graph>.bin
: "${BENCH_DATASETS:=/data/datasets}"
# Everything the benchmark generates (third-party builds, converted graphs, results). Not versioned.
: "${BENCH_WORK:=$BENCH_DIR/work}"
: "${BENCH_DEPS:=$BENCH_WORK/deps}"
: "${BENCH_CONVERTED:=$BENCH_WORK/graphs}"
: "${BENCH_RESULTS:=$BENCH_WORK/results}"

# Target GPU. BENCH_GPU is the CUDA device index; the SYCL runtime is restricted to the same device.
: "${BENCH_GPU:=0}"
: "${BENCH_CUDA_ARCH:=70}" # 70 = V100, 80 = A100, 90 = H100

# Experiment size.
: "${BENCH_FRAMEWORKS:=sygraph gunrock cugraph tigr adds gap}"
: "${BENCH_ALGOS:=bfs sssp bc cc pr kcore tc}"
: "${BENCH_GRAPHS:=roadNet-CA road_usa hollywood-2009 soc-LiveJournal1 soc-orkut kron_g500-logn21 indochina-2004 soc-twitter-2010}"
: "${BENCH_NUM_SOURCES:=10}" # sources per graph for bfs, sssp and bc
: "${BENCH_RUNS:=5}"         # repetitions for the source-free algorithms (cc, pr, kcore, tc)
: "${BENCH_TIMEOUT:=1800}"   # seconds allowed to one process before it is killed and reported as a timeout

# Algorithm parameters shared by every framework.
: "${BENCH_PR_DAMPING:=0.85}"
: "${BENCH_PR_EPSILON:=1e-6}"
: "${BENCH_PR_MAX_ITER:=100}"

# Extra command-line arguments of the SYgraph examples, per algorithm.
: "${SYGRAPH_BFS_ARGS:=--advance push}"
: "${SYGRAPH_PR_ARGS:=}"
: "${SYGRAPH_KCORE_ARGS:=}"

# Pinned third-party versions, so that results can be reproduced.
: "${GUNROCK_REPO:=https://github.com/gunrock/gunrock.git}"
: "${GUNROCK_COMMIT:=845c062}"
: "${CUGRAPH_VERSION:=26.10.*}"
: "${CUGRAPH_CUDA:=cu12}" # cu13 wheels do not support Volta
: "${TIGR_REPO:=https://github.com/AutomataLab/Tigr.git}"
: "${TIGR_COMMIT:=a9b7c08}"
: "${ADDS_REPO:=https://github.com/Leo9660/MLMQ.git}" # ADDS is the baseline shipped with MLMQ
: "${ADDS_COMMIT:=77d81ab}"
: "${GAP_REPO:=https://github.com/sbeamer/gapbs.git}"
: "${GAP_COMMIT:=941462c}"

# Fixed sources, so that every framework starts from the same vertices. The first BENCH_NUM_SOURCES are used.
declare -A BENCH_SOURCES=(
  ["roadNet-CA"]="63595 69413 162712 215065 231882 242756 291628 313321 337137 380410 402093 416848 444743 499791 553050 611383 638912 758449 1008246 1319242"
  ["hollywood-2009"]="121253 1035649 602451 904248 865517 854930 31922 623076 807819 486820 320853 927132 517242 884131 247188 42013 214421 1002581 258499 59764"
  ["soc-orkut"]="698989 2688210 950649 659341 2612682 1854563 2629341 801571 2159475 545720 2873415 2219636 302210 657473 2851808 168592 2252915 2107278 301658 230095"
  ["soc-LiveJournal1"]="3872779 4826321 2059506 2266461 3494912 1107803 1912513 3779727 344173 446875 2593191 4575639 107249 2513291 2473871 4203909 1107036 4688748 751713 443344"
  ["kron_g500-logn21"]="608753 687052 989381 593082 403988 2062447 846121 624295 237579 639491 1685862 998599 1924764 756640 1763921 1118330 203738 773360 1845612 153582"
  ["indochina-2004"]="3984130 5904856 4075838 2512972 1751525 7057152 5988778 5845227 6558921 1684466 4697238 2528468 4209542 2590411 86450 6164426 1090065 579022 6415315 410319"
  ["road_usa"]="15461103 7942598 16420899 12528723 12571386 16170009 11736720 22964899 3939411 7320340 17422563 5891858 18925178 15123690 15923591 14754673 5814204 5288336 19117321 1961107"
  ["soc-twitter-2010"]="447625 1642633 974033 129222 1933298 344092 811158 232494 931048 223517 1190836 1051365 1694577 586027 1368976 1548584 952578 251119 306387 1740693"
)

# Algorithms that start from a source vertex.
BENCH_SOURCE_ALGOS="bfs sssp bc"

bench_graph_bin() { echo "$BENCH_DATASETS/$1/$1.bin"; }

# The sources of a graph, space separated.
bench_sources() {
  local all=(${BENCH_SOURCES[$1]:-})
  if [[ ${#all[@]} -eq 0 ]]; then
    echo "No sources configured for graph $1 in config.sh" >&2
    return 1
  fi
  echo "${all[@]:0:$BENCH_NUM_SOURCES}"
}

bench_has_source() { [[ " $BENCH_SOURCE_ALGOS " == *" $1 "* ]]; }

export CUDA_VISIBLE_DEVICES=$BENCH_GPU
: "${ONEAPI_DEVICE_SELECTOR:=cuda:0}"
export ONEAPI_DEVICE_SELECTOR
