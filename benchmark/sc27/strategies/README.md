# Four ways to process a hypergraph (Fig. 3)

Fig. 3 ("why current approaches fall short") plots BFS (left) and s-connected components with s = 2 (right) computed
in four ways: clique expansion, star expansion and sparse linear algebra on the GPU (`run_strategies.sh`,
`run_scc.sh`), and the existing native hypergraph frameworks, which run on the CPU: Hygra for BFS and NWHypergraph for
s-connected components (`run_cpu_native.sh`, section "Native frameworks on the CPU"). Our GPU native implementation
(`native` rows) is not in Fig. 3; its rows stay in the raw CSVs for the evaluation. PageRank is kept as data only.

The study behind Fig. 3 of the SC'27 paper ("why current approaches fall short"). It measures the time and the peak
GPU memory of BFS and PageRank on a hypergraph processed in four ways:

| Strategy | What runs on the GPU | Program |
|----------|----------------------|---------|
| `clique` | clique expansion (u - v when they share a hyperedge), as a graph | SYgraph graph examples `bfs`, `pr` |
| `star`   | star (bipartite) expansion, n + m vertices, every pin in both directions, as a graph | SYgraph graph examples `bfs`, `pr` |
| `spla`   | incidence matrix H with cuSPARSE: two SpMVs (H^T, then H) per BFS level or PageRank iteration | `spla_bfs_pr.cu` |
| `native` | SYgraph hypergraph algorithms (`HypergraphBFS`, `HypergraphPR`) | examples `hyper_bfs`, `hyper_pr` |

## Datasets and aliases

The paper names the inputs by these aliases (suffix: C = communities, G = group memberships, T = trackers). The
mapping lives in one place in code, the `DATASETS` table in the setup cell of `../sc27_plots.ipynb`, which also writes
it with the counts to `../figures/datasets.csv`; keep this table in step with it. Inputs are listed by pins.

| Input | Alias | Description | Vertices | Hyperedges | Pins |
|---|---|---|---:|---:|---:|
| `coauth-MAG-History` | MAG-H | co-authorship (MAG, History) | 1,034,876 | 1,813,147 | 2,398,702 |
| `coauth-DBLP` | DBLP | co-authorship (DBLP) | 1,930,378 | 3,700,681 | 10,326,773 |
| `com-friendster` | FS-C | Friendster communities | 7,944,949 | 1,620,991 | 23,479,217 |
| `com-orkut` | OK-C | Orkut communities | 2,322,299 | 15,301,901 | 107,080,530 |
| `livejournal` | LJ-G | LiveJournal group memberships | 3,201,203 | 7,489,073 | 112,307,385 |
| `web` | WEB-T | web trackers | 27,665,730 | 12,756,244 | 140,613,762 |
| `orkut-group` | OK-G | Orkut group memberships | 2,783,196 | 8,730,857 | 327,037,487 |

## Files

- `hg_expand.cpp`: writes the star and clique expansions in SYgraph's binary CSR format. Before the clique expansion is
  built it is sized: the upper bound sum_e |e|(|e|-1), then the exact deduplicated edge count when counting is
  affordable. A CSR larger than the GPU memory (`STRAT_GPU_BYTES`, 32 GiB) is not built: the input is reported as OOM
  with its projected size. It also runs a host BFS whose reached-vertex count validates every GPU BFS.
- `spla_bfs_pr.cu`: the cuSPARSE program. Both H and H^T are stored as CSR (the transposed SpMV on a CSR is much
  slower). BFS masks the visited hyperedges and vertices after each SpMV; PageRank follows `HypergraphPR`'s formula.
  Timed with CUDA events after one untimed warm-up run (so cuSPARSE's lazy initialisation is excluded); `-c` checks
  the levels or ranks against a host reference.
- `gpu_mem.py`: runs one command and polls NVML every 20 ms; reports the peak device memory attributed to the
  command's processes (and, as a cross-check, the growth of the device's used memory).
- `run_strategies.sh`: builds everything, expands the inputs, runs strategies x algorithms x inputs.
- Fig. 3 (section "Fig. 3" of `../sc27_plots.ipynb`) shows BFS (left) and s-connected components with s = 2 (right),
  for `clique`, `star`, `spla` and `native-cpu`. The PageRank results are not plotted.
- `run_cpu_native.sh`, `host_mem.py`, `hygra2nw.cpp`: the CPU native frameworks (section below).
- `results/v100s-cpu/`: their raw results (`bfs_raw.csv`, `scc_raw.csv`, `env.txt`, `NOTES.txt`).
- `results/v100s/`: the raw results used in the paper (`raw.csv`, `env.txt`, the expansion statistics).

## Reproduce

Requirements: oneAPI DPC++ (`icpx`) with the CUDA backend, CUDA 12 (nvcc, cuSPARSE), g++ with OpenMP, CMake 3.24+,
Python 3.10+ with `pynvml` (or `nvidia-ml-py`), pandas, matplotlib, seaborn and jupyter.

```sh
source /opt/intel/oneapi/setvars.sh
# Inputs: <name>.hgr (hMETIS) or <name>.bin (SYgraph binary incidence) in STRAT_HYPERGRAPHS
STRAT_HYPERGRAPHS=/data/hypergraphs benchmark/sc27/strategies/run_strategies.sh
# -> benchmark/work/sc27-strategies/results/<date>-<host>/{raw.csv,env.txt,stats/,logs/}

cd benchmark/sc27
STRATEGIES_RAW=<results dir>/raw.csv jupyter nbconvert --to notebook --execute --inplace sc27_plots.ipynb
# -> figures/strategies.{png,pdf,csv}
```

The inputs are `coauth-MAG-History`, `coauth-DBLP` (hMETIS, from ScHoLP) and Hygra's `com-friendster`, `com-orkut`,
`livejournal`, `web`, `orkut-group` (rebuilt from SNAP/KONECT as SYgraph `.bin`); missing ones are skipped. The
expanded graphs go to `STRAT_EXPANDED` (default `$STRAT_HYPERGRAPHS/strategies`): the star expansions take about
2x the input. `STRAT_EXPAND_ONLY=1` stops after the CPU-side expansion.

Settings (environment, defaults in the script): `STRAT_INPUTS`, `STRAT_STRATEGIES`, `STRAT_ALGOS`, `STRAT_RUNS` (5),
`STRAT_BFS_ADVANCE` (`hybrid`, for both SYgraph's graph and hypergraph BFS), `STRAT_PR_ITERS` (20),
`STRAT_WAIT_IDLE` (1: wait until no other process uses the GPU before each run), and from `../../config.sh`
`BENCH_GPU`, `BENCH_TIMEOUT`, `BENCH_CUDA_ARCH`, `BENCH_PR_DAMPING`. `SYGRAPH_BIN` can point to an existing Release
build of the examples.

## What is measured

- Each run is one process, under `gpu_mem.py`. Time is the algorithm alone with the data already on the GPU:
  `Total Host Time` of the SYgraph examples (wall clock around `run()`, queue drained on both sides) and CUDA events
  for cuSPARSE. Loading, expansion and upload are excluded. Memory is the peak device memory of the process, so it
  includes the input on the GPU, the algorithm state and the runtime's context.
- BFS starts from vertex 0 of the hypergraph (the source used for these inputs in the evaluation tracker), which is
  vertex 0 in both expansions too. A BFS run is `invalid` unless it reaches exactly the vertices of the host BFS
  (on the star expansion: vertices plus hyperedges); the first run of each configuration also runs the program's own
  `-c` validation.
- PageRank runs exactly `STRAT_PR_ITERS` iterations in every strategy (the stopping rules differ: SYgraph's graph
  PageRank uses the L-infinity change, the others L1), so the times compare the same amount of work. On the clique and
  star expansions it is graph PageRank, which ranks differently from the hypergraph random walk: that is part of
  what the figure argues.
- `raw.csv` columns: `strategy,algorithm,input,run,time_ms,peak_mem_mb,status,iterations,reached,projected_mb`.
  `status` is `ok`, `oom` (expansion too large, or the run failed to allocate), `timeout`, `error` or `invalid`;
  `projected_mb` is the projected CSR size of an expansion that was not built; `iterations` is the BFS levels or
  PageRank iterations reported by the program.

## Results on the V100S (`results/v100s/`)

The clique expansion fits the GPU only for `coauth-MAG-History` and `coauth-DBLP`. Its projected CSR size is the exact
deduplicated count for `com-friendster` (77 GB) and `com-orkut` (402 GB); for `livejournal`, `web` and `orkut-group`
(hyperedges of up to 11.6M pins) counting was too expensive and the projection is the upper bound sum_e |e|(|e|-1).
Every BFS reached the same vertices as the host reference, and the PageRank `-c` checks passed on `coauth-MAG-History`,
`coauth-DBLP` and `com-friendster`.

The BFS rows of `raw.csv` come from a rerun (`env.bfs.txt`) after the native BFS fix on branch
`native-bfs-direction` (merged here): a per-side edge-based direction rule (alpha 7.5, the graph BFS's 15 per side;
beta 24; one setting for every input) and a level claim without compare-and-swap, the benign race the graph BFS
already uses (on CUDA the compare-and-swap carried a system-scope fence per call). The earlier BFS rows are kept in
`raw.bfs-before.csv`. Median hybrid BFS times (ms) after the fix, clique / star / sparse LA / native:

| Alias | Clique | Star | Sparse LA | Native (before) |
|---|---:|---:|---:|---:|
| MAG-H | 5.8 | 8.6 | 5.2 | 5.9 (7.0) |
| DBLP | 5.8 | 12.3 | 15.4 | 9.4 (10.4) |
| FS-C | OOM | 14.3 | 57.4 | 9.6 (13.0) |
| OK-C | OOM | 24.5 | 92.2 | 16.6 (29.2) |
| LJ-G | OOM | 43.2 | 70.8 | 31.5 (58.4) |
| WEB-T | OOM | 42.5 | 125.6 | 33.7 (57.2) |
| OK-G | OOM | 22.8 | 109.9 | 17.2 (55.6) |

Native is the fastest on the five inputs where the clique expansion does not fit; on the two small ones the clique
expansion (and on MAG-H sparse LA) is faster. BFS memory: native stores the same arrays as the star expansion (both
sides of the incidence), so their peaks are within 5%; sparse LA, which stores H and H^T without the extra per-side
arrays, peaks 15-23% lower on the large inputs.

## Fig. 3: s-connected components (`run_scc.sh`)

Fig. 3 of the paper uses s-connected components of the hyperedges (two hyperedges are adjacent when they share at
least s vertices), for s = 2 and s = 4, by the same four strategies:

| Strategy | What runs on the GPU | Program |
|----------|----------------------|---------|
| `clique` | not expressible: the clique expansion loses which vertices formed a hyperedge. Not run, status `n/a` | - |
| `star`   | materialise the s-line graph (two passes of the s-overlap operator: count, then write), copy it to the host, build a symmetric CSR, load it as a graph (the hypergraph is freed first) and run graph CC | `examples/s_line/s_line_cc` |
| `spla`   | overlap matrix C = H^T H with cuSPARSE SpGEMM, entries >= s above the diagonal, GPU union-find | `spla_scc.cu` |
| `native` | `HypergraphSCC`: the s-overlap operator feeds a lock-free union-find, no s-line graph | `examples/s_line --algo scc` |

```sh
source /opt/intel/oneapi/setvars.sh
STRAT_HYPERGRAPHS=/data/hypergraphs benchmark/sc27/strategies/run_scc.sh
# -> benchmark/work/sc27-strategies/results/scc-<date>-<host>/{raw.csv,env.txt,logs/}
```

- Time is everything after the input is on the GPU: building the s-line graph or the overlap matrix is part of the
  strategy. Each run is one process under `gpu_mem.py`; 5 runs (median), 3 when the first run takes more than a
  minute, 1 above five minutes; 20-minute timeout (`SCC_TIMEOUT`). Settings: `SCC_S` (`2 4`), `SCC_STRATEGIES`.
- Every strategy that finishes must find the same number of components and of non-trivial components as the native
  run (otherwise `invalid`); the first run on the two coauth inputs also runs each program's `-c` host check.
- OOM: `s_line_cc` refuses an s-line graph larger than one device allocation and reports its edge count;
  `spla_scc` reports the nonzeros of C when cuSPARSE got that far, otherwise the bound sum_v deg(v)^2. `projected_mb`
  is the CSR the strategy would need (s-line graph: offsets + 2 x (index + value) per edge; C: index + value).
- The native strategy's memory is mostly the s-overlap operator's partition pools, a budget set by
  `overlap::Config::pool_memory_fraction` (default 40% of the device memory). Fig. 3 runs native with 10%
  (`SCC_NATIVE_ARGS=--pool-fraction 0.1`, one setting for every input). `results/v100s-scc/native_pool_sweep_s2.csv`
  has the sweep behind that choice (s = 2): 10% halves the peak memory of the large inputs (17-20 GB -> 7-11 GB) at the
  same speed on com-friendster, com-orkut and livejournal, 10% slower on web and 40% slower on orkut-group; smaller
  budgets cost more time.
- `raw.csv` columns: `strategy,algorithm,input,run,time_ms,peak_mem_mb,status,components,nontrivial,projected_mb`,
  with `algorithm` = `scc-s<s>`. Results used in the paper: `results/v100s-scc/`.

## Native frameworks on the CPU (`run_cpu_native.sh`)

The existing native hypergraph frameworks run on the CPU, so the "native" bars of Fig. 3 come from them:

- **Hygra** (github.com/jshun/ligra, `apps/hyper/HyperBFS`, commit 8763202, OpenMP): BFS from the same source. Input:
  Hygra's binary hypergraph, written by `hg_expand --hygra`. One line added to `HyperBFS.C` prints the reached vertices
  from the first, untimed call; every input reaches the same vertices as the host reference. Time: median of 5 timed
  rounds, input in memory.
- **NWHypergraph** (github.com/pnnl/NWHypergraph, `bench/scc.exe`, commit 7352026, TBB): s-connected components,
  s = 2, default loader and CC version. Input: its serialized edge list, written by `hygra2nw.cpp`. Time: s-line graph
  construction plus CC (its own timers), one process per run. The non-trivial component counts equal ours on every
  input that finished (NWHypergraph drops the singleton hyperedges, so totals are not compared).

Both use every hardware thread of the host (2x Xeon Gold 5218, 64 threads, 187 GB). Memory is the peak resident set
of the process (`host_mem.py`), plotted on the same axis as the GPU peaks and labelled as host memory; the 32 GB line
bounds the GPU bars only. A run is killed when its resident set passes 160 GB (recorded as `oom`) or after 30 minutes
(`timeout`): NWHypergraph hit the first on WEB-T (after 29 minutes) and the second on OK-G (the s-line construction
alone took 536 s, 106 GB resident at the kill).

```bash
benchmark/sc27/strategies/run_cpu_native.sh   # clones and builds both in ~/ext (CPU_EXT), converts the inputs
# -> benchmark/work/sc27-strategies/results/cpu-<date>-<host>/{bfs_raw.csv,scc_raw.csv,env.txt,logs/}
```

| Alias | Hygra BFS | NWHypergraph s = 2 |
|---|---:|---:|
| MAG-H | 31 ms / 161 MB | 247 ms / 206 MB |
| DBLP | 42 ms / 761 MB | 5.3 s / 1.6 GB |
| FS-C | 49 ms / 1.5 GB | 3.1 s / 1.4 GB |
| OK-C | 91 ms / 3.2 GB | 318 s / 48 GB |
| LJ-G | 56 ms / 2.3 GB | 99 s / 20 GB |
| WEB-T | 166 ms / 6.6 GB | OOM (host, > 160 GB) |
| OK-G | 64 ms / 4.1 GB | timeout (30 min) |

## Fig. 3 (v2): BFS and s-BFS by every framework (`run_frameworks.sh`)

The second version of Fig. 3 runs the same algorithm in both panels, BFS (s = 1) and s-BFS (s = 2: two hyperedges are
adjacent when they share at least two vertices), on the four large inputs (OK-C, LJ-G, WEB-T, OK-G) plus DBLP, the one input where the clique expansion fits, and runs
every strategy with several frameworks, on the GPU and on the CPU:

| Strategy | Framework | Device | s = 1 | s = 2 |
|---|---|---|---|---|
| clique | SYgraph, Gunrock, cuGraph / GAPBS, Ligra | GPU / CPU | `--clique` (clique expansion built from the incidence, timed as conversion); OOM on the large inputs (`hg_expand` projection) | n/a |
| star / s-line | SYgraph | GPU | `bfs` on the star expansion | `s_line_cc --algo bfs`: s-line graph built on the GPU |
| star / s-line | Gunrock (essentials) | GPU | `gunrock_bfs.cu` | same, on the s-line graph |
| star / s-line | cuGraph (pylibcugraph) | GPU | `graph_export.cpp` + `cugraph_bfs.py` | same |
| star / s-line | GAPBS | CPU | `gapbs_bfs.cc` | same |
| star / s-line | Ligra | CPU | `ligra_bfs.C` | same |
| sparse LA | cuSPARSE | GPU | `spla_bfs_pr.cu bfs` (SpMV pair) | `spla_scc.cu --bfs`: SpGEMM H^T H, entries >= s, BFS |
| sparse LA | GraphBLAS + LAGraph | CPU | `grb_bfs.cpp`: masked vxm on H, H^T | `grb_bfs.cpp`: mxm, select, `LAGr_BreadthFirstSearch` |
| native | Hygra | CPU | `HyperBFS` | (no s-BFS) |
| native | NWHypergraph | CPU | `hybfs.exe`: top-down hypergraph BFS | `sbfs.exe`: s-line graph, then BFS |
| native | SYgraph (ours) | GPU | `hyper_bfs` | `s_line --algo sbfs` (not plotted in Fig. 3) |

Gunrock, cuGraph, GAPBS and Ligra have no hypergraph input: the star expansion or the s-line graph is built from the
incidence in memory by `host_graph.hpp` (OpenMP; the s-line graph in two passes, count then fill, with a dense counter
per thread) and handed to them (Gunrock and cuGraph upload it). For s = 2 the s-line graph size is counted first on
the GPU (`s_line --algo count`); a graph above a framework's budget (28 GB for the GPU frameworks, 150 GB for the CPU
ones) is recorded as `oom` with its projected CSR size without being built, as the drivers would after their own
count pass.

**Sources.** BFS starts from vertex 0 (as in the first version). s-BFS starts from hyperedge 0, which on all four inputs
is the smallest id of the largest s = 2 component (`s_line --algo scc` prints it); the old default of `s_line`, the
hyperedge with the most two-hop work, reaches only itself on some inputs. NWHypergraph renumbers the hyperedges of its
s-line graph (its "squeeze"); `sbfs.exe` was patched to keep that map and translate the source (and to print the
reached count, and to accept `-r` in its usage string): `nwhypergraph-sbfs.patch`. Its hypergraph BFS (`hybfs.exe`)
starts from a hyperedge; the same patch adds `--node v` (start from the first hyperedge of vertex v, here 0) and the
reached vertex count. It runs with `-B 64`: the default 32 frontier bins crash with 64 threads (one bin per thread).

**Time.** Conversion is everything from the incidence in memory (both sides, as every reader builds them) to the
structure the BFS runs on, upload included: the star expansion or s-line graph and the framework's own graph (and for
cuGraph the copy through /dev/shm is not counted); for sparse LA the upload of H and H^T (s = 1) plus H^T H and its
threshold (s = 2); for SYgraph's native code the device hypergraph (its host transpose of the incidence is timed on a
copy and subtracted). Reading the file is excluded everywhere; so is the CUDA/SYCL context creation. Hygra reads its
own binary format and has no conversion; NWHypergraph's conversion is its s-line graph construction (its own timers; none for its BFS, which runs on the
bipartite adjacency it reads).
Compute is the BFS: median of 5 runs inside one process (drivers, Hygra, SYgraph native; NWHypergraph prints the mean
of its 5 trials), or median of 3 processes for single-shot programs (SYgraph graph BFS, cuSPARSE, `s_line_cc`). The
star expansion of the SYgraph graph BFS is read from `.star.bin`: its conversion is the upload plus the host build time
measured by `graph_export` on the same input.

**Memory, limits, validation.** As in the first version: peak device memory (`gpu_mem.py`) for GPU runs, peak resident
set (`host_mem.py`, killed above 160 GB) for CPU runs, 30-minute timeout. Every run that finishes must reach the same
nodes as the others: s = 1 against `hg_expand`'s host BFS (vertices, or vertices + hyperedges on the star expansion),
s = 2 against the native GPU run.

`raw.csv` columns: `strategy,framework,device,algorithm,input,run,conversion_ms,compute_ms,peak_mem_mb,status,reached,projected_mb`
(`algorithm` = `bfs` or `sbfs-s2`). The figure: `fig3_frameworks.py [raw.csv]` -> `../figures/strategies.{png,pdf,csv}` (the same as the notebook's Fig. 3 section).

```sh
source /opt/intel/oneapi/setvars.sh
benchmark/sc27/strategies/run_frameworks.sh  # frameworks in ~/frameworks (Gunrock, GAPBS, GraphBLAS/LAGraph, cuGraph venv), ~/ext (Hygra, NWHypergraph)
# -> benchmark/work/sc27-strategies/results/fw-<date>-<host>/{raw.csv,env.txt,logs/}
```

Framework versions (`results/v100s-sbfs/env.txt`): Gunrock essentials 845c062 (sm_70, NVIDIA backend), GAPBS
(master), Ligra/Hygra 8763202, NWHypergraph 7352026 (+ the `sbfs.exe` patch above), SuiteSparse:GraphBLAS 10.5.4 and
LAGraph 1.2.2 (built from source), cuGraph 26.12 (pip `pylibcugraph-cu12`; Volta is still supported).
