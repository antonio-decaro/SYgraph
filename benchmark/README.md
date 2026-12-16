# Benchmark

Scripts that compare SYgraph with other GPU graph frameworks and reproduce the results end to end:
build every framework at a pinned version, run the same algorithms on the same graphs from the same sources,
and summarise the timings.

| Framework | Version | Algorithms |
|-----------|---------|------------|
| SYgraph   | this checkout | bfs, sssp, bc, cc, pr, kcore, tc |
| [Gunrock](https://github.com/gunrock/gunrock) (essentials) | `GUNROCK_COMMIT` in `config.sh` | bfs, sssp, bc, pr, kcore, tc |
| [cuGraph](https://github.com/rapidsai/cugraph) (pylibcugraph) | `CUGRAPH_VERSION` in `config.sh` | bfs, sssp, bc, cc, pr, kcore, tc |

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

Requirements: a SYCL compiler with the CUDA backend for SYgraph (`SYGRAPH_CXX`, default `icpx`), CUDA 12.4 or newer
and CMake 3.24 or newer for Gunrock, Python 3.10 or newer for cuGraph. If the system CUDA is older, point CMake at
another toolkit with `CUDACXX=<toolkit>/bin/nvcc` when running `setup/gunrock.sh` (a conda environment with
`cuda-nvcc`, `cuda-cudart-dev` and `cuda-libraries-dev` is enough). `BENCH_WORK` can move the builds, the converted
graphs and the results to a larger disk: the Matrix Market copies of the largest graphs take tens of GB.

## Inputs

Graphs are the SYgraph binary CSR files, `$BENCH_DATASETS/<graph>/<graph>.bin`. SYgraph and cuGraph read them
directly; Gunrock only reads Matrix Market, so `tools/bin2mtx.py` writes a copy into `work/graphs` the first time it
is needed. The copy keeps every stored edge and weight, so all frameworks process the same graph.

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

Known differences between the frameworks:

- BFS is push-only in all three by default (`SYGRAPH_BFS_ARGS`; Gunrock and cuGraph are not direction-optimising).
- PageRank: SYgraph stops on the L-infinity change, cuGraph on the L1 change; Gunrock uses its own built-in
  damping (0.85) and tolerance (1e-6) whatever `config.sh` says.
- BC is the single-source dependency from each source (cuGraph: `k` = that source, not normalised).
- Gunrock has no connected components example, so cc compares SYgraph and cuGraph only.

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

`studies/bfs-hybrid-sweep.sh` sweeps the alpha and beta thresholds of the hybrid BFS.
