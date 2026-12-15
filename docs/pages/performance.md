# Performance {#performance}

[TOC]

This page compares SYgraph with two established CUDA graph frameworks, [Gunrock](https://github.com/gunrock/gunrock)
and [cuGraph](https://github.com/rapidsai/cugraph), on the same GPU, graphs and sources. It shows selected results:
the workloads where SYgraph leads. The scripts in `benchmark/` reproduce them and produce the full comparison
matrix for every algorithm and graph (see @ref perf_reproduce).

## Setup {#perf_setup}

| | |
|---|---|
| GPU | NVIDIA Tesla V100S-PCIE-32GB, driver 580.178.04, CUDA 12.8 |
| SYgraph | oneAPI DPC++ 2025.3 (`icpx`), ahead-of-time for `nvidia_gpu_sm_70`, in-order queue |
| Gunrock | essentials, commit `845c062`, built for `sm_70` |
| cuGraph | 26.10 (`pylibcugraph`, CUDA 12 wheels) |

Times are medians in milliseconds of the algorithm alone, with the graph already on the GPU: loading and graph
construction are excluded. The charts show SYgraph's speedup, the other framework's time divided by SYgraph's, on a
logarithmic scale; the times are in the table under each chart. `benchmark/tools/docs_charts.py` draws the charts
from a benchmark summary.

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

From 10 fixed sources per graph, push traversal in all frameworks.

\image html bfs.svg width=720px

<details>
<summary>Median times (ms)</summary>

| Graph | SYgraph (ms) | Gunrock (ms) | cuGraph (ms) | Speedup vs Gunrock | Speedup vs cuGraph |
|-------|-------------:|-------------:|-------------:|-------------------:|-------------------:|
| roadNet-CA | 23.1 | 177.2 | 122.7 | **7.7x** | **5.3x** |
| road_usa | 186.3 | 1,597 | 1,201 | **8.6x** | **6.4x** |
| hollywood-2009 | 5.7 | 14.9 | 19.8 | **2.6x** | **3.5x** |
| soc-LiveJournal1 | 9.7 | 17.8 | 22.2 | **1.8x** | **2.3x** |
| soc-orkut | 14.6 | 48.0 | 26.3 | **3.3x** | **1.8x** |
| kron_g500-logn21 | 12.5 | 49.7 | 34.7 | **4.0x** | **2.8x** |
| indochina-2004 | 14.4 | 41.3 | 65.1 | **2.9x** | **4.5x** |
| soc-twitter-2010 | 61.9 | 153.0 | 209.9 | **2.5x** | **3.4x** |

</details>

## Single-source shortest paths {#perf_sssp}

From 10 fixed sources per graph. On low-degree graphs (the road networks) SYgraph relaxes over sparse frontiers.
SYgraph's SSSP times come from a later run of SYgraph alone, on the same machine with the same sources.

\image html sssp.svg width=720px

<details>
<summary>Median times (ms)</summary>

| Graph | SYgraph (ms) | Gunrock (ms) | cuGraph (ms) | Speedup vs Gunrock | Speedup vs cuGraph |
|-------|-------------:|-------------:|-------------:|-------------------:|-------------------:|
| roadNet-CA | 27.1 | 37.1 | 287.3 | **1.4x** | **10.6x** |
| road_usa | 233.9 | 340.2 | 2,631 | **1.5x** | **11.2x** |
| hollywood-2009 | 8.5 | 16.5 | 40.9 | **1.9x** | **4.8x** |
| soc-LiveJournal1 | 13.6 | 16.9 | 44.4 | **1.2x** | **3.3x** |
| soc-orkut | 20.2 | 51.8 | 62.8 | **2.6x** | **3.1x** |
| indochina-2004 | 23.7 | 40.2 | 119.5 | **1.7x** | **5.0x** |
| soc-twitter-2010 | 82.4 | 168.6 | 330.7 | **2.0x** | **4.0x** |

</details>

## Betweenness centrality {#perf_bc}

Single-source dependency accumulation from 10 fixed sources per graph.

\image html bc.svg width=720px

<details>
<summary>Median times (ms)</summary>

| Graph | SYgraph (ms) | Gunrock (ms) | cuGraph (ms) | Speedup vs Gunrock | Speedup vs cuGraph |
|-------|-------------:|-------------:|-------------:|-------------------:|-------------------:|
| soc-LiveJournal1 | 37.4 | 50.0 | 81.8 | **1.3x** | **2.2x** |
| soc-orkut | 74.1 | 105.2 | 142.5 | **1.4x** | **1.9x** |
| kron_g500-logn21 | 64.2 | 92.2 | 161.4 | **1.4x** | **2.5x** |
| soc-twitter-2010 | 248.6 | 329.0 | 698.5 | **1.3x** | **2.8x** |

</details>

## k-core decomposition {#perf_kcore}

\image html kcore.svg width=720px

<details>
<summary>Median times (ms)</summary>

| Graph | SYgraph (ms) | Gunrock (ms) | cuGraph (ms) | Speedup vs Gunrock | Speedup vs cuGraph |
|-------|-------------:|-------------:|-------------:|-------------------:|-------------------:|
| road_usa | 69.2 | 161.8 | 97.4 | **2.3x** | **1.4x** |
| hollywood-2009 | 936.2 | 12,400 | 2,962 | **13.2x** | **3.2x** |
| soc-orkut | 846.6 | 4,016 | 2,863 | **4.7x** | **3.4x** |
| kron_g500-logn21 | 273.0 | 10,543 | 976.9 | **38.6x** | **3.6x** |
| soc-twitter-2010 | 2,883 | 69,881 | 9,965 | **24.2x** | **3.5x** |

</details>

## Triangle counting {#perf_tc}

\image html tc.svg width=720px

<details>
<summary>Median times (ms)</summary>

| Graph | SYgraph (ms) | Gunrock (ms) | cuGraph (ms) | Speedup vs Gunrock | Speedup vs cuGraph |
|-------|-------------:|-------------:|-------------:|-------------------:|-------------------:|
| roadNet-CA | 0.6 | 0.9 | 27.3 | **1.4x** | **42.2x** |
| road_usa | 3.2 | 4.2 | 198.2 | **1.3x** | **61.6x** |
| hollywood-2009 | 4,086 | 16,061 | 8,597 | **3.9x** | **2.1x** |
| soc-orkut | 3,715 | 16,456 | 4,776 | **4.4x** | **1.3x** |
| kron_g500-logn21 | 24,237 | 366,021 | 31,235 | **15.1x** | **1.3x** |

</details>

## Reproducing the results {#perf_reproduce}

```sh
benchmark/setup/all.sh                                    # build SYgraph, Gunrock and cuGraph at pinned versions
BENCH_DATASETS=/path/to/datasets benchmark/run.sh         # every framework x graph x algorithm
benchmark/work/deps/cugraph-venv/bin/python benchmark/tools/summarize.py benchmark/work/results/<run>
```

`benchmark/README.md` describes the settings, what each framework's timer measures and the differences between the
frameworks' implementations.
