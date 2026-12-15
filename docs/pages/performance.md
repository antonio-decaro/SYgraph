# Performance {#performance}

[TOC]

This page compares SYgraph with two established CUDA graph frameworks, [Gunrock](https://github.com/gunrock/gunrock)
and [cuGraph](https://github.com/rapidsai/cugraph), on breadth-first search and single-source shortest paths, on the
same NVIDIA A100, graphs and sources. It shows selected results: the workloads where SYgraph leads. The scripts in
`benchmark/` reproduce them and produce the full comparison matrix for every algorithm and graph (see
@ref perf_reproduce).

\htmlonly
<link rel="stylesheet" href="perf-charts.css">
<script src="perf-data.js"></script>
<script src="perf-charts.js"></script>
\endhtmlonly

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
under each chart gives the medians and SYgraph's speedup, the other framework's median divided by SYgraph's.
`benchmark/tools/docs_perf.py` writes the charts' data and the tables from a benchmark run.

| Graph | Vertices | Edges | Kind |
|-------|---------:|------:|------|
| roadNet-CA | 2.0 M | 5.5 M | road network |
| road_usa | 23.9 M | 57.7 M | road network |
| hollywood-2009 | 1.1 M | 115.0 M | collaboration |
| soc-LiveJournal1 | 4.8 M | 69.0 M | social |
| soc-orkut | 3.0 M | 212.7 M | social |
| kron_g500-logn21 | 2.1 M | 182.1 M | synthetic (Kronecker) |
| indochina-2004 | 7.4 M | 194.1 M | web crawl |
| soc-twitter-2010 | 21.3 M | 530.1 M | social |

## Breadth-first search {#perf_bfs}

Push traversal in all frameworks.

\htmlonly
<div class="perf-chart" data-algo="bfs"></div>
\endhtmlonly

<!-- perf-table:bfs -->
<!-- perf-table:bfs -->

## Single-source shortest paths {#perf_sssp}

Road networks use the sparse-frontier path of SYgraph (average degree below 8).

\htmlonly
<div class="perf-chart" data-algo="sssp"></div>
\endhtmlonly

<!-- perf-table:sssp -->
<!-- perf-table:sssp -->

## Reproducing the results {#perf_reproduce}

```sh
export BENCH_CUDA_ARCH=80 BENCH_DATASETS=/path/to/datasets
benchmark/setup/all.sh                    # build SYgraph, Gunrock and cuGraph at pinned versions
BENCH_ALGOS="bfs sssp" benchmark/run.sh   # every framework x graph, for the algorithms on this page
benchmark/work/deps/cugraph-venv/bin/python benchmark/tools/summarize.py benchmark/work/results/<run>
```

`benchmark/README.md` describes the settings, what each framework's timer measures and the differences between the
frameworks' implementations.
