# Performance {#performance}

[TOC]

This page compares SYgraph with two established CUDA graph frameworks, [Gunrock](https://github.com/gunrock/gunrock)
and [cuGraph](https://github.com/rapidsai/cugraph), on breadth-first search and single-source shortest paths, on the
same NVIDIA A100, graphs and sources. It reports every graph of the benchmark, including the ones where another
framework is faster. The scripts in `benchmark/` reproduce the results and produce the full comparison matrix for
every algorithm and graph (see @ref perf_reproduce).

\htmlonly
<link rel="stylesheet" href="perf-charts.css">
<script src="perf-data.js"></script>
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

Times are medians in milliseconds of the algorithm alone, over 10 fixed sources per graph, with the graph already on
the GPU: loading and graph construction are excluded. Each chart shows the median time of every framework (bar,
logarithmic axis) and every individual run (dots); hover over or focus a bar to read the time of each run. The table
under each chart gives the medians and SYgraph's speedup, the other framework's median divided by SYgraph's:
bold where SYgraph is faster, below 1x where the other framework is.
`benchmark/tools/docs_perf.py` writes the charts' data and the tables from a benchmark run.

## Breadth-first search {#perf_bfs}

Push traversal in all frameworks.

\htmlonly
<div class="perf-chart" data-algo="bfs"></div>
\endhtmlonly

<!-- perf-table:bfs -->
| Graph | SYgraph (ms) | Gunrock (ms) | cuGraph (ms) | Speedup vs Gunrock | Speedup vs cuGraph |
|-------|-----:|-----:|-----:|-----:|-----:|
| roadNet-CA | 28.1 | 400.9 | 139.4 | **14.3x** | **5.0x** |
| road_usa | 218.9 | 3,969 | 1,437 | **18.1x** | **6.6x** |
| hollywood-2009 | 5.9 | 16.2 | 23.9 | **2.8x** | **4.1x** |
| soc-LiveJournal1 | 6.8 | 14.3 | 22.1 | **2.1x** | **3.2x** |
| soc-orkut | 6.8 | 16.5 | 25.8 | **2.4x** | **3.8x** |
| kron_g500-logn21 | 6.2 | 25.8 | 36.3 | **4.2x** | **5.9x** |
| indochina-2004 | 18.7 | 58.2 | 77.9 | **3.1x** | **4.2x** |
| soc-twitter-2010 | 34.1 | 94.5 | 210.2 | **2.8x** | **6.2x** |
<!-- perf-table:bfs -->

## Single-source shortest paths {#perf_sssp}

SYgraph runs `SSSP_BellmanFord`, the default of the `sssp` example. Road networks use its sparse-frontier path
(average degree below 8). On soc-LiveJournal1 Gunrock is faster than SYgraph; a second run confirmed it.

\htmlonly
<div class="perf-chart" data-algo="sssp"></div>
\endhtmlonly

<!-- perf-table:sssp -->
| Graph | SYgraph (ms) | Gunrock (ms) | cuGraph (ms) | Speedup vs Gunrock | Speedup vs cuGraph |
|-------|-----:|-----:|-----:|-----:|-----:|
| roadNet-CA | 29.3 | 45.1 | 350.0 | **1.5x** | **11.9x** |
| road_usa | 234.0 | 411.8 | 2,944 | **1.8x** | **12.6x** |
| hollywood-2009 | 10.2 | 20.3 | 46.3 | **2.0x** | **4.5x** |
| soc-LiveJournal1 | 11.5 | 9.2 | 45.4 | 0.80x | **3.9x** |
| soc-orkut | 15.8 | 21.7 | 51.3 | **1.4x** | **3.2x** |
| kron_g500-logn21 | 14.4 | 34.9 | 66.5 | **2.4x** | **4.6x** |
| indochina-2004 | 31.4 | 52.7 | 158.9 | **1.7x** | **5.1x** |
| soc-twitter-2010 | 63.6 | 137.4 | 305.1 | **2.2x** | **4.8x** |
<!-- perf-table:sssp -->

## Reproducing the results {#perf_reproduce}

```sh
export BENCH_CUDA_ARCH=80 BENCH_DATASETS=/path/to/datasets
benchmark/setup/all.sh                    # build SYgraph, Gunrock and cuGraph at pinned versions
BENCH_ALGOS="bfs sssp" benchmark/run.sh   # every framework x graph, for the algorithms on this page
benchmark/work/deps/cugraph-venv/bin/python benchmark/tools/summarize.py benchmark/work/results/<run>
# Update this page: charts' data, datasets and tables
benchmark/work/deps/cugraph-venv/bin/python benchmark/tools/docs_perf.py benchmark/work/results/<run> "$BENCH_DATASETS"
```

`benchmark/README.md` describes the settings, what each framework's timer measures and the differences between the
frameworks' implementations.
