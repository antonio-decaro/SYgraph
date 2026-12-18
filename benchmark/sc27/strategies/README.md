# Four ways to process a hypergraph on the GPU (Fig. 3)

Two variants of the study: BFS and PageRank (`run_strategies.sh`, kept as data) and s-connected components
(`run_scc.sh`, the one plotted in Fig. 3, last section).

The study behind Fig. 3 of the SC'27 paper ("why current approaches fall short"). It measures the time and the peak
GPU memory of BFS and PageRank on a hypergraph processed in four ways:

| Strategy | What runs on the GPU | Program |
|----------|----------------------|---------|
| `clique` | clique expansion (u - v when they share a hyperedge), as a graph | SYgraph graph examples `bfs`, `pr` |
| `star`   | star (bipartite) expansion, n + m vertices, every pin in both directions, as a graph | SYgraph graph examples `bfs`, `pr` |
| `spla`   | incidence matrix H with cuSPARSE: two SpMVs (H^T, then H) per BFS level or PageRank iteration | `spla_bfs_pr.cu` |
| `native` | SYgraph hypergraph algorithms (`HypergraphBFS`, `HypergraphPR`) | examples `hyper_bfs`, `hyper_pr` |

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
- The BFS/PageRank results below are not plotted any more: Fig. 3 (section "Fig. 3" of `../sc27_plots.ipynb`) shows s-connected components, see the last section.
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
- The native strategy's memory includes the s-overlap operator's partition pools, sized up to
  `overlap::Config::pool_memory_fraction` (40%) of the device memory when the input has very large hyperedges.
- `raw.csv` columns: `strategy,algorithm,input,run,time_ms,peak_mem_mb,status,components,nontrivial,projected_mb`,
  with `algorithm` = `scc-s<s>`. Results used in the paper: `results/v100s-scc/`.
