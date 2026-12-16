# Performance {#performance}

[TOC]

This page compares SYgraph with other graph frameworks on breadth-first search and single-source shortest paths, on the
same NVIDIA A100, graphs and sources: the CUDA frameworks [Gunrock](https://github.com/gunrock/gunrock),
[cuGraph](https://github.com/rapidsai/cugraph) and [Tigr](https://github.com/AutomataLab/Tigr), the specialised GPU
SSSP [ADDS](https://github.com/Leo9660/MLMQ) (asynchronous dynamic delta-stepping), and, as a CPU reference, the
[GAP Benchmark Suite](https://github.com/sbeamer/gapbs) on the host's processor. It reports every graph of the benchmark, including the ones where another
framework is faster. The scripts in `benchmark/` reproduce the results and produce the full comparison matrix for
every algorithm and graph (see @ref perf_reproduce).

\htmlonly
<link rel="stylesheet" href="perf-charts.css">
<script src="perf-data.js"></script>
<script src="perf-hybrid.js"></script>
<script src="perf-charts.js"></script>
\endhtmlonly

## Datasets {#perf_datasets}

Eight graphs from public collections, from road networks with two or three edges per vertex and hundreds to thousands
of BFS levels, to social, web and synthetic graphs with tens to a hundred edges per vertex and a few tens of levels. The chart places each graph by its
average degree and its BFS depth, the median number of levels of the benchmark's BFS runs from its 10 sources; the
two decide whether a traversal is limited by the number of iterations or by the work per iteration. Hover over or
focus a dot for the description of the graph.

\htmlonly
<div class="perf-datasets"></div>
\endhtmlonly

<!-- perf-datasets -->
| Graph | Description | Vertices | Edges | Avg. degree | Max. degree | Symmetric | BFS depth | Origin |
|-------|-------------|-----:|-----:|-----:|-----:|:---:|-----:|-------|
| roadNet-CA | Road network of California: intersections and road segments. | 2.0 M | 5.5 M | 2.8 | 12 | yes | 673 | SNAP |
| road_usa | Road network of the whole United States, from the 9th DIMACS challenge. | 23.9 M | 57.7 M | 2.4 | 9 | yes | 5823 | SuiteSparse, DIMACS10 |
| hollywood-2009 | Actors linked when they appeared in the same film. | 1.1 M | 115.0 M | 100.9 | 11,469 | yes | 9 | LAW |
| soc-LiveJournal1 | LiveJournal friendship links, directed. | 4.8 M | 69.0 M | 14.2 | 20,293 | no | 15 | SNAP |
| soc-orkut | Friendships of the Orkut social network. | 3.0 M | 212.7 M | 71.0 | 27,466 | yes | 8 | Network Repository |
| kron_g500-logn21 | Kronecker graph of the Graph500 generator, scale 21. | 2.1 M | 182.1 M | 86.8 | 213,906 | yes | 6 | SuiteSparse, DIMACS10 |
| indochina-2004 | Web crawl of the country domains of Indochina, directed. | 7.4 M | 194.1 M | 26.2 | 6,985 | no | 41 | LAW |
| soc-twitter-2010 | Twitter follower graph of 2010. | 21.3 M | 530.1 M | 24.9 | 698,112 | yes | 17 | Network Repository |
<!-- perf-datasets -->

## Setup {#perf_setup}

| | |
|---|---|
| GPU | NVIDIA A100-SXM4-80GB, driver 580.82.07, CUDA 12.8 |
| SYgraph | oneAPI DPC++ 2026.2 (`icpx`), ahead-of-time for `nvidia_gpu_sm_80`, in-order queue |
| Gunrock | essentials, commit `845c062`, built for `sm_80` |
| cuGraph | 26.10 (`pylibcugraph`, CUDA 12 wheels) |
| Tigr | commit `a9b7c08`, built for `sm_80` |
| ADDS | as shipped with MLMQ, commit `77d81ab`, integer weights, built for `sm_80` |
| GAP | commit `941462c`, `g++ -O3 -fopenmp`, 64 threads on one AMD EPYC 7763 (64 cores) of the GPU node |

Times are medians in milliseconds of the algorithm alone, over 10 fixed sources per graph, with the graph already on
the GPU (in memory for GAP): loading and graph construction are excluded. Each framework's own timer is used; SYgraph's
timed region also allocates its frontiers, while Tigr and ADDS allocate and initialise everything before their timer
starts. Tigr's times on this page are its iteration loop only and do not yet include its virtual-node
transformation of the graph, the preprocessing it runs before every traversal (`benchmark/README.md` details what each timer measures). Each chart shows the median time of every framework (bar,
logarithmic axis) and every individual run (dots); hover over or focus a bar to read the time of each run. The table
under each chart gives the medians and, in parentheses, SYgraph's speedup, the other framework's median divided by
SYgraph's: bold where SYgraph is faster, below 1x where the other framework is.
`benchmark/tools/docs_perf.py` writes the charts' data and the tables from a benchmark run.

## Breadth-first search {#perf_bfs}

Push traversal in the GPU frameworks; GAP uses its direction-optimizing BFS, which switches to pull on large
frontiers. SYgraph is faster than Gunrock and cuGraph on every graph. Tigr is faster than SYgraph on every graph but
road_usa, where SYgraph is 5.3x faster; GAP, on the CPU, is faster on roadNet-CA, hollywood-2009 and kron_g500-logn21.
Gunrock's BFS is slower than its SSSP on the road networks because of per-iteration allocations (see
`benchmark/README.md`).

\htmlonly
<div class="perf-chart" data-algo="bfs"></div>
\endhtmlonly

<!-- perf-table:bfs -->
| Graph | SYgraph (ms) | Gunrock (ms) | cuGraph (ms) | Tigr (ms) | GAP (CPU) (ms) |
|-------|-----:|-----:|-----:|-----:|-----:|
| roadNet-CA | 28.1 | 400.9 (**14.3x**) | 139.4 (**5.0x**) | 20.5 (0.73x) | 20.5 (0.73x) |
| road_usa | 218.9 | 3,969 (**18.1x**) | 1,437 (**6.6x**) | 1,163 (**5.3x**) | 381.4 (**1.7x**) |
| hollywood-2009 | 5.9 | 16.2 (**2.8x**) | 23.9 (**4.1x**) | 2.7 (0.46x) | 3.6 (0.62x) |
| soc-LiveJournal1 | 6.8 | 14.3 (**2.1x**) | 22.1 (**3.2x**) | 4.9 (0.71x) | 11.9 (**1.7x**) |
| soc-orkut | 6.8 | 16.5 (**2.4x**) | 25.8 (**3.8x**) | 5.6 (0.84x) | 8.0 (**1.2x**) |
| kron_g500-logn21 | 6.2 | 25.8 (**4.2x**) | 36.3 (**5.9x**) | 5.2 (0.83x) | 3.4 (0.55x) |
| indochina-2004 | 18.7 | 58.2 (**3.1x**) | 77.9 (**4.2x**) | 13.1 (0.70x) | 72.6 (**3.9x**) |
| soc-twitter-2010 | 34.1 | 94.5 (**2.8x**) | 210.2 (**6.2x**) | 28.3 (0.83x) | 48.2 (**1.4x**) |
<!-- perf-table:bfs -->

## Single-source shortest paths {#perf_sssp}

Road networks use the sparse-frontier path of SYgraph (average degree below 8). SYgraph is faster than cuGraph on
every graph and than Gunrock on every graph but soc-LiveJournal1, where Gunrock is faster (a second run on a dedicated
GPU confirmed it). The specialised GPU solvers are faster on most graphs: Tigr on every graph but road_usa, ADDS on
six of the eight, by about 4.5x on the road networks, while SYgraph is faster than ADDS on kron_g500-logn21 and
soc-twitter-2010. SYgraph is faster than GAP on all eight.

\htmlonly
<div class="perf-chart" data-algo="sssp"></div>
\endhtmlonly

<!-- perf-table:sssp -->
| Graph | SYgraph (ms) | Gunrock (ms) | cuGraph (ms) | Tigr (ms) | ADDS (ms) | GAP (CPU) (ms) |
|-------|-----:|-----:|-----:|-----:|-----:|-----:|
| roadNet-CA | 29.3 | 45.1 (**1.5x**) | 350.0 (**11.9x**) | 25.4 (0.87x) | 6.5 (0.22x) | 31.9 (**1.1x**) |
| road_usa | 234.0 | 411.8 (**1.8x**) | 2,944 (**12.6x**) | 1,361 (**5.8x**) | 52.5 (0.22x) | 363.3 (**1.6x**) |
| hollywood-2009 | 10.2 | 20.3 (**2.0x**) | 46.3 (**4.5x**) | 3.0 (0.29x) | 4.1 (0.40x) | 14.5 (**1.4x**) |
| soc-LiveJournal1 | 11.5 | 9.2 (0.80x) | 45.8 (**4.0x**) | 5.2 (0.45x) | 6.7 (0.58x) | 30.9 (**2.7x**) |
| soc-orkut | 15.8 | 21.7 (**1.4x**) | 51.3 (**3.2x**) | 5.9 (0.38x) | 9.0 (0.57x) | 39.7 (**2.5x**) |
| kron_g500-logn21 | 14.4 | 34.9 (**2.4x**) | 66.5 (**4.6x**) | 5.3 (0.37x) | 18.0 (**1.2x**) | 33.0 (**2.3x**) |
| indochina-2004 | 31.4 | 52.7 (**1.7x**) | 158.9 (**5.1x**) | 13.8 (0.44x) | 10.7 (0.34x) | 35.3 (**1.1x**) |
| soc-twitter-2010 | 63.6 | 137.4 (**2.2x**) | 305.1 (**4.8x**) | 30.4 (0.48x) | 94.1 (**1.5x**) | 203.6 (**3.2x**) |
<!-- perf-table:sssp -->

## Hybrid breadth-first search {#perf_hybrid}

SYgraph's BFS can also run direction-optimizing (`bfs_direction::hybrid`): it pushes from the frontier while the
frontier is small, switches to pulling into the unvisited vertices when the frontier's out-edges exceed the unexplored
edges divided by α, and switches back to push when the frontier holds fewer than n / β vertices and is shrinking. The
heatmaps sweep both thresholds on every graph, with 10 fixed sources per graph and one run per pair and source. Each
cell is coloured by the speedup of that pair over push-only BFS from the same sources, blue where the hybrid is faster
and orange where it is slower; the best pair of each graph is outlined, and the dashed cell is the pair with the best
geometric-mean speedup over all graphs. Hover over a cell, or focus a heatmap and move with the arrow keys, for the time
of every run and the number of levels that pulled.

This sweep ran on an NVIDIA V100S, not on the A100 of the sections above, and its times are the sum of the durations of
the BFS kernels measured by SYgraph's profiler (`-V` in the bfs example) rather than the wall-clock time of the run: they
are not comparable with the tables above, and the speedups are relative to push BFS in the same sweep. On the
scale-free graphs the best pairs are 1.1x to 2.6x faster than push, nearly all with α = 1 or 5, which pull only on the
largest frontiers; on indochina-2004, a web graph with a long tail of levels, pulling earlier is up to several times
slower than push. Many neighbouring pairs are within run-to-run noise of each other, so the best pair of a graph is
less meaningful than the region around it. On the road networks every pair is slower than push: their frontiers never grow large enough for
pulling to pay off, and the per-level bookkeeping of the hybrid costs more than it saves.

\htmlonly
<div class="perf-hybrid"></div>
\endhtmlonly

<!-- perf-table:hybrid -->
| Graph | Push (ms) | Hybrid, α=1 β=10 (ms) | Best α | Best β | Hybrid, best (ms) | Pull levels (best) |
|-------|-----:|-----:|-----:|-----:|-----:|-----:|
| roadNet-CA | 31.7 | 42.5 (0.75x) | 10 | 10k | 42.3 (0.75x) | 0 of 703 |
| road_usa | 417.2 | 529.0 (0.79x) | 1 | 1 | 525.2 (0.79x) | 0 of 6037 |
| hollywood-2009 | 3.7 | 2.8 (**1.34x**) | 1 | 100k | 2.7 (**1.36x**) | 5 of 9 |
| soc-LiveJournal1 | 7.5 | 6.8 (**1.11x**) | 1 | 1 | 6.5 (**1.14x**) | 2 of 16 |
| soc-orkut | 12.6 | 6.5 (**1.92x**) | 1 | 10 | 6.5 (**1.92x**) | 2 of 8 |
| kron_g500-logn21 | 11.1 | 4.3 (**2.58x**) | 5 | 1 | 4.2 (**2.64x**) | 2 of 6 |
| indochina-2004 | 10.3 | 10.2 (**1.01x**) | 1 | 1 | 10.1 (**1.01x**) | 1 of 41 |
| soc-twitter-2010 | 58.0 | 30.4 (**1.91x**) | 1 | 10 | 30.4 (**1.91x**) | 3 of 17 |
<!-- perf-table:hybrid -->

## Reproducing the results {#perf_reproduce}

```sh
export BENCH_CUDA_ARCH=80 BENCH_DATASETS=/path/to/datasets
benchmark/setup/all.sh                    # build SYgraph, Gunrock and cuGraph at pinned versions
BENCH_ALGOS="bfs sssp" benchmark/run.sh   # every framework x graph, for the algorithms on this page
benchmark/work/deps/cugraph-venv/bin/python benchmark/tools/summarize.py benchmark/work/results/<run>
# Update this page: charts' data, datasets and tables
benchmark/work/deps/cugraph-venv/bin/python benchmark/tools/docs_perf.py benchmark/work/results/<run> "$BENCH_DATASETS"
# Hybrid BFS: sweep alpha and beta, then update the heatmaps and their table
benchmark/studies/bfs-hybrid-sweep.sh -o benchmark/work/results/<sweep>
benchmark/work/deps/cugraph-venv/bin/python benchmark/tools/docs_perf.py --hybrid benchmark/work/results/<sweep>
```

`benchmark/README.md` describes the settings, what each framework's timer measures and the differences between the
frameworks' implementations.
