# s-overlap benchmark

Compares the s-overlap operator (`sygraph::operators::overlap`, driven by `examples/s_line`) with two baselines on
the s-line graph of a hypergraph, where two hyperedges are adjacent when they share at least `s` vertices:

| Implementation | What it does |
|----------------|--------------|
| SYgraph `s_line` | `count`: s-line edges; `scc`: s-connected components; `sbfs`: s-BFS from the hyperedge with the most two-hop work; `build`: the s-line edge list on the host |
| `cpu_sline` | Per-hyperedge counting with a dense counter array per thread (Liu et al., IPDPS'22), OpenMP; `count` and `scc` |
| `spgemm_sline` | C = Hᵀ H with cuSPARSE SpGEMM, then the entries above the diagonal with C(f, e) >= s; `count` only |

## Build

```sh
g++ -O3 -fopenmp -std=c++20 benchmark/s_overlap/cpu_sline.cpp -o benchmark/s_overlap/cpu_sline
nvcc -O3 -std=c++17 -arch=sm_70 benchmark/s_overlap/spgemm_sline.cu -lcusparse -o benchmark/s_overlap/spgemm_sline
```

SYgraph's `s_line` is built with the examples (`-DSYGRAPH_BUILD_EXAMPLES=ON`).

## Run

```sh
DATA=/path/to/hgr/files OUT=s_overlap.csv benchmark/s_overlap/run.sh
```

Inputs are hMETIS `.hgr` files or SYgraph binary incidence files (`.bin`, uint32 offsets and indices). Every tool prints the median of its repetitions, timed around the algorithm only:
the hypergraph is already in memory (on the GPU for SYgraph and SpGEMM). SYgraph's `build` includes the copy of
the edge list to the host. `s_line -c` validates a run against a host implementation.
