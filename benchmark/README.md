# Benchmark

Scripts that compare SYgraph with other GPU graph frameworks and reproduce the results end to end:
build every framework at a pinned version, run the same algorithms on the same graphs from the same sources,
and summarise the timings.

| Framework | Version | Algorithms |
|-----------|---------|------------|
| SYgraph   | this checkout | bfs, sssp, bc, cc, pr, kcore, tc |
| [Gunrock](https://github.com/gunrock/gunrock) (essentials) | `GUNROCK_COMMIT` in `config.sh` | bfs, sssp, bc, pr, kcore, tc |
| [cuGraph](https://github.com/rapidsai/cugraph) (pylibcugraph) | `CUGRAPH_VERSION` in `config.sh` | bfs, sssp, bc, cc, pr, kcore, tc |
| [Tigr](https://github.com/AutomataLab/Tigr) | `TIGR_COMMIT` | bfs, sssp |
| [ADDS](https://github.com/Leo9660/MLMQ) (asynchronous delta-stepping, PPoPP'21, as shipped with MLMQ) | `ADDS_COMMIT` | sssp |
| [GAP Benchmark Suite](https://github.com/sbeamer/gapbs) (CPU, OpenMP) | `GAP_COMMIT` | bfs, sssp |

## Quick start

```sh
# 1. Build or install every framework into benchmark/work/deps (once)
benchmark/setup/all.sh

# 2. Run the whole matrix: frameworks x graphs x algorithms
BENCH_DATASETS=/data/datasets benchmark/run.sh

# 3. Summarise: medians, speedups, one chart per algorithm
benchmark/work/deps/cugraph-venv/bin/python benchmark/tools/summarize.py benchmark/work/results/<run>
```

`run.sh -f "sygraph gunrock" -a "bfs sssp" -g "roadNet-CA"` restricts a run. Every setting lives in
`config.sh` and can be overridden from the environment (graphs, sources, repetitions, GPU, CUDA architecture,
pinned versions, PageRank parameters, extra SYgraph flags).

GAP runs on the CPU with every core OpenMP is given: run it (`run.sh -f gap`) on the machine whose CPU should be
measured, for example a Slurm job on a GPU node with `OMP_NUM_THREADS` set; `env.txt` records the thread count and the
CPU model. ADDS needs the Boost headers (`BOOST_INCLUDE`). Tigr and ADDS are built with their own Makefile flags for
`BENCH_CUDA_ARCH`; ADDS needs one patch (`patches/adds/`): it appends its average time to a hard-coded `/workspace/...`
file and crashes when that directory does not exist, so the patch skips the file when it cannot be opened.

Requirements: a SYCL compiler with the CUDA backend for SYgraph (`SYGRAPH_CXX`, default `icpx`), CUDA 12.4 or newer
and CMake 3.24 or newer for Gunrock, Python 3.10 or newer for cuGraph. If the system CUDA is older, point CMake at
another toolkit with `CUDACXX=<toolkit>/bin/nvcc` when running `setup/gunrock.sh` (a conda environment with
`cuda-nvcc`, `cuda-cudart-dev` and `cuda-libraries-dev` is enough). `BENCH_WORK` can move the builds, the converted
graphs and the results to a larger disk: the Matrix Market copies of the largest graphs take tens of GB.

## Inputs

Graphs are the SYgraph binary CSR files, `$BENCH_DATASETS/<graph>/<graph>.bin`. SYgraph and cuGraph read them
directly; Gunrock only reads Matrix Market, so `tools/bin2mtx.py` writes a copy into `work/graphs` the first time it
is needed. Tigr (text edge list), ADDS (Galois `.gr`) and GAP (`.sg`, `.wsg`) get copies written by
`tools/bin2formats.py`, cached the same way. These three take integer weights: the weights of the graphs are integral,
except kron_g500-logn21, whose small integers are stored as the bit patterns of denormal floats; they are written as
those integers, which are proportional to the float weights and give the same shortest paths. The copy keeps every stored edge and weight, so all frameworks process the same graph.

Gunrock's triangle counting and cuGraph's cc, kcore and tc only accept symmetric graphs. For them the edges are checked
(the directed flag of the binary files is not reliable): Gunrock gets the lower triangle as a symmetric matrix, cuGraph
a graph marked symmetric. On a graph that is not symmetric these runs are reported as errors.

Each graph has a fixed list of sources in `config.sh`; bfs, sssp and bc use the first `BENCH_NUM_SOURCES`.
The other algorithms are repeated `BENCH_RUNS` times.

## What is timed

Only the algorithm, with the graph already on the GPU. Loading, conversion and graph construction are excluded.

- SYgraph: `Total Host Time` printed by the examples, a wall-clock timer around `run()` that drains the queue
  before and after. One process per source or repetition.
- Gunrock: the GPU timer returned by each algorithm's `run()`. bfs, sssp, bc and pr run all sources in one process,
  after an untimed warm-up run.
- cuGraph: wall clock around the pylibcugraph call, with a device synchronisation on both sides. One process per
  algorithm and graph, after an untimed warm-up run.

- Tigr: its virtual-node transformation of the graph ("Transformation finished in", added by `patches/tigr/`) plus
  "Processing finished in", a host timer around its iteration loop. One process per source. The transformation is
  preprocessing that Tigr needs before every traversal, so it is counted; the copy of the transformed graph to the GPU
  is not, like the graph upload of the other frameworks.
- ADDS: "Measured time for sample", a CUDA-event timer around its delta estimation and the SSSP. One process per
  source; ADDS runs each source 8 times, and the time recorded is the median of the last 7. ADDS occasionally hangs (the same
  source completes when run again), so each run gets `ADDS_TIMEOUT` seconds and up to `ADDS_ATTEMPTS` attempts; the
  log records every hang.
- GAP: "Trial Time", the kernel alone. One process per source with an untimed warm-up trial.

Allocation and initialisation: SYgraph's timed `run()` allocates and fills its frontiers; the distance and parent
arrays are allocated and initialised by `init()`, outside the timer. Tigr and ADDS allocate every array, copy the graph
and initialise the distances before their timer starts, so their timed region holds less than SYgraph's.

Known differences between the frameworks:

- BFS is push-only in SYgraph, Gunrock, cuGraph and Tigr (`SYGRAPH_BFS_ARGS`; Gunrock and cuGraph are not
  direction-optimising); GAP uses its direction-optimising BFS.
- PageRank: SYgraph stops on the L-infinity change, cuGraph on the L1 change; Gunrock uses its own built-in
  damping (0.85) and tolerance (1e-6) whatever `config.sh` says.
- BC is the single-source dependency from each source (cuGraph: `k` = that source, not normalised).
- Gunrock has no connected components example, so cc compares SYgraph and cuGraph only.
- Gunrock runs with its shipped defaults. Each iteration of its BFS and SSSP frees and allocates a few small
  temporaries; in BFS no other small allocation is alive at that point, so the CUDA driver unmaps its small-allocation
  chunk and the next `cudaMalloc` maps it again (about 0.27 ms per iteration on an A100, against 0.005 ms in SSSP).
  On road graphs, with hundreds of iterations, this dominates Gunrock's BFS time and makes it slower than its SSSP.
  `--advance_load_balance merge_path` was 1.5-1.7x faster than the default on roadNet-CA and hollywood-2009.

## Output

Each run writes `work/results/<date>-<host>/`:

- `raw.csv`: one row per timed run (`framework,algorithm,graph,source,run,time_ms,status`), with `timeout` or
  `error` rows for failures;
- `env.txt`: GPU, driver, CUDA, framework versions and settings;
- `logs/<framework>/<algorithm>/<graph>.log`: the full output of every command;
- after `summarize.py`: `summary.csv`, `summary.md` and `<algorithm>.png`.

## Adding a framework

Write `frameworks/<name>.sh` with four functions, `<name>_check`, `<name>_supports <algo>`, `<name>_version` and
`<name>_run <algo> <graph> <log>`, plus `setup/<name>.sh`, and add the name to `BENCH_FRAMEWORKS`. `_run` executes
through `bench_exec` and reports each timing with `bench_record`; see `frameworks/gunrock.sh`.

## Other studies

`studies/bfs-hybrid-sweep.sh` sweeps the alpha and beta thresholds of SYgraph's hybrid BFS (grid in `HYBRID_ALPHAS` and
`HYBRID_BETAS`, the first `HYBRID_NUM_SOURCES` sources of each graph), with push-only and pull-only BFS from the same
sources as references, one process per run. It writes `hybrid.csv`
(`graph,source,mode,alpha,beta,time_ms,iterations,pull_steps,status`) and `logs/sygraph-hybrid/<graph>.log`;
`tools/docs_perf.py --hybrid <dir>` turns it into the heatmaps and the table of the Performance page.
