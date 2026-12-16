# Built-in Algorithms {#algorithms}

[TOC]

`sygraph::algorithms` provides ready-to-use implementations of common graph algorithms, built from the operators on
@ref operators. They are also good starting points for writing your own algorithms.

## Common interface

Every algorithm is a class template on the graph type, used in the same way:

```cpp
sygraph::algorithms::BFS bfs{G};   // keeps a reference to G; G must outlive bfs
bfs.init(source);                  // allocates and initialises the device state
bfs.run();                         // runs on the graph's queue and blocks until done
auto result = bfs.getDistances();  // copies the result to a host std::vector
```

- `init(...)` must be called before `run()`, otherwise `run()` throws `std::runtime_error`. Calling `init` again
  starts over, for example from a new source.
- `reset()` frees the device state.
- Getters copy from device memory and block.
- Class template argument deduction works, so `BFS bfs{G}` needs no template arguments.

| Algorithm | Class | `init` | Result |
|-----------|-------|--------|--------|
| Breadth-first search | `BFS` | `init(source)` | Hop distances and parents |
| Single-source shortest paths | `SSSP_BellmanFord`, `SSSP_DeltaStepping` | `init(source)` | Weighted distances |
| Connected components | `CC` | `init(source)` | Component labels |
| Betweenness centrality | `BC` | `init(source)` | Single-source dependency scores |
| Triangle counting | `TC` | `init()` | Number of triangles |
| PageRank | `PR` | `init(weighted = false)` | Rank of each vertex |
| K-core decomposition | `KCORE` | `init()` | Core number of each vertex |

## BFS — breadth-first search

```cpp
sygraph::algorithms::BFS bfs{G};
bfs.init(source);
auto details = bfs.run(sygraph::algorithms::bfs_direction::hybrid, /*alpha=*/15.0f, /*beta=*/24.0f);

std::vector<edge_t>   dist    = bfs.getDistances();  // hops from source; G.getVertexCount() + 1 if unreachable
std::vector<vertex_t> parents = bfs.getParents();    // vertex_t(-1) for the source and unreachable vertices
```

`run(direction, alpha, beta)` returns a `BFSRunDetails` with the number of `iterations` and the sets of iterations
that ran as `push_steps` and `pull_steps`.

| `bfs_direction` | Behaviour |
|-----------------|-----------|
| `push` (default) | Every level expands the out-edges of the frontier. |
| `pull` | Every level lets each unvisited vertex look for a parent among its in-neighbours. |
| `hybrid` | Direction-optimising BFS. Starts with push, switches to pull when the frontier's out-edges exceed `unexplored / alpha` and are growing, and switches back to push when the frontier holds fewer than `n / beta` vertices and is shrinking. `unexplored` counts the in-edges of the unvisited vertices, the edges a pull step may read. |

Pull steps only visit the vertices not reached yet: BFS keeps the set of visited vertices and passes it to the pull
advance as its input frontier. In a level-synchronous BFS, the visited in-neighbours of an unvisited vertex are all on
the current level, so the sources that pull accepts are the same as with the current frontier, while the vertices
reached at earlier levels are skipped. The heuristic keeps `unexplored` as a running total, updated with the degrees
of each level's new vertices, instead of recomputing it over the whole graph.

When the graph's average degree is below 8, as in road networks, the `push` search runs on `sparse` frontiers (see
@ref frontiers) with the `automatic` load balancer, so each level costs time proportional to its size. Other graphs
use `mlb` frontiers. Create the queue with `sycl::property::queue::in_order()`, as the examples do: the sparse search
then waits only for the loop condition at each level (about 25% faster on road networks than an out-of-order queue).

Hybrid mode does well on low-diameter, scale-free graphs, where a few middle levels cover most of the graph. On
high-diameter graphs such as road networks, pull rarely pays off: use `push`. The `bfs` example uses `alpha = 15` and
`beta = 24` by default. For directed graphs, build the graph with `props.directed = true` so that pull can traverse
the incoming edges.

Single-vertex getters `getDistance(v)` and `getParent(v)` also exist.

## SSSP — single-source shortest paths

Two algorithms, subclasses of the abstract `SSSP`, which holds the state and the results: `SSSP_BellmanFord` and
`SSSP_DeltaStepping`.

```cpp
sygraph::algorithms::SSSP_BellmanFord sssp{G};      // or: SSSP_DeltaStepping sssp{G, /*delta=*/32};
sssp.init(source);
sssp.run();

auto dist = sssp.getDistances();
for (size_t v = 0; v < dist.size(); ++v) {
  if (dist[v] == decltype(sssp)::unreachable()) { /* not reachable */ }
}
```

To choose at run time, hold either through the base class, as the `sssp` example does:

```cpp
std::unique_ptr<sygraph::algorithms::SSSP<decltype(G)>> sssp;
if (use_delta_stepping) {
  sssp = std::make_unique<sygraph::algorithms::SSSP_DeltaStepping<decltype(G)>>(G, delta);
} else {
  sssp = std::make_unique<sygraph::algorithms::SSSP_BellmanFord<decltype(G)>>(G);
}
sssp->init(source);
sssp->run();
```

`SSSP_BellmanFord` is a frontier-based, label-correcting algorithm (parallel Bellman-Ford). Each iteration relaxes the
out-edges of the vertices whose distance improved, using an atomic minimum; the improved vertices form the next
frontier. It is the default of the `sssp` example and the algorithm behind the SSSP numbers on @ref performance.

`SSSP_DeltaStepping` is the near-far variant of delta-stepping. Only the vertices whose distance is below the current
threshold are relaxed; the advance sends the others to a far pile. When none is left below the threshold, the next
bucket starts at the smallest distance in the far pile (`compute::reduce`), the threshold becomes that distance plus
`delta`, and `filter::split` moves the vertices below it to the near frontier. `delta` must be greater than 0
(otherwise `std::invalid_argument`); `setDelta()` changes it for the next run.

Delta-stepping relaxes fewer edges than Bellman-Ford when the weights vary. With unit weights Bellman-Ford already
relaxes each vertex once, so delta-stepping only adds the bucket bookkeeping. A small delta means many small buckets; a
large one approaches Bellman-Ford. A common starting point is the average weight times the warp width (32), divided
by the average degree. On a V100S, with unit weights, delta-stepping with delta 32 was 11–13% faster than
Bellman-Ford on soc-LiveJournal1 and hollywood-2009, and 10% slower on road networks (30% with delta 8).

Both algorithms run on `sparse` frontiers with the `automatic` load balancer when the graph's average degree is below
8, as in road networks, and on `mlb` frontiers otherwise (see @ref frontiers). As for BFS, create the queue with
`sycl::property::queue::in_order()`: the sparse Bellman-Ford loop then waits only for its loop condition.

- Distances have the graph's weight type. Edge weights should be non-negative.
- `unreachable()` is `std::numeric_limits<weight_t>::max()`.
- `getParents()` is not implemented yet, and throws.

## CC — connected components

```cpp
sygraph::algorithms::CC cc{G};
cc.init(/*source=*/0);
cc.run();
std::vector<vertex_t> labels = cc.getLabels();   // equal labels <=> same component
```

Label propagation: each vertex starts with its own id as its label, and labels propagate along edges with an atomic
maximum until no label changes. When it finishes, every vertex is labelled with the **largest vertex id** of its
component. The algorithm is meant for **undirected** graphs; on a directed graph, labels only flow along edge
direction. The `source` argument seeds the initial frontier, and does not limit the result to its own component.

## BC — betweenness centrality

```cpp
sygraph::algorithms::BC bc{G};
bc.init(source);
bc.run();
auto delta = bc.getCentrality();
```

Brandes' algorithm for one source. A forward BFS sweep counts the shortest paths (σ) and saves the frontier of every
level. A backward sweep over the saved levels accumulates the dependencies (δ). `getCentrality()` returns, for every
vertex *v*, the dependency of the source on *v*: the sum, over all targets *t*, of the fraction of shortest
*source → t* paths that pass through *v*. Shortest paths count hops, and edge weights are ignored.

For exact betweenness centrality, sum the result over all sources. For an approximation, sum it over a random sample of
sources:

```cpp
std::vector<double> total(G.getVertexCount(), 0.0);
for (vertex_t s : sources) {
  bc.init(s);
  bc.run();
  auto d = bc.getCentrality();
  for (size_t v = 0; v < d.size(); ++v) { total[v] += d[v]; }
}
```

The values have type `BC<GraphT>::centrality_t`: the weight type if it is floating point, `float` otherwise.

## TC — triangle counting

```cpp
sygraph::algorithms::TC tc{G};
tc.init();
tc.run();
size_t triangles = tc.getNumTriangles();
```

For every edge *(u, v)* with *u < v*, merges the sorted adjacency lists of *u* and *v* and counts their common
neighbours. The graph must be **undirected**, with each adjacency list sorted, as the readers produce it.
`getNumTriangles(v)` returns the per-vertex counter, which is not the number of triangles that contain *v*: the sum of
the counters is three times the triangle count.

## PR — PageRank

```cpp
sygraph::algorithms::PR pr{G};
pr.init(/*weighted=*/false);
auto details = pr.run(sygraph::algorithms::pr_direction::push,
                      /*damping=*/0.85f, /*epsilon=*/1e-6f, /*max_iter=*/100);
std::vector<float> ranks = pr.getRanks();   // sums to 1
```

Power iteration with teleportation. The rank of dangling vertices (no out-edges) is redistributed uniformly. The
iteration stops when the largest change of any rank (L∞ norm) falls below `epsilon`, or after `max_iter` iterations.
With `init(true)`, a vertex splits its rank among its out-edges in proportion to their weights, which must be
non-negative. Otherwise it splits evenly.

| `pr_direction` | Behaviour |
|----------------|-----------|
| `push` (default) | Each vertex adds its contribution to its out-neighbours with atomic additions. |
| `pull` | Each vertex sums the contributions of its in-neighbours (inverse CSR). No atomics. |
| `hybrid` | Push for power-law graphs (max out-degree > √n). Otherwise push for the first `alpha × max_iter` iterations, then pull. |
| `probe` | Times one push and one pull iteration, then uses the faster one. |

`PRRunDetails` reports the number of `iterations`, the iterations that ran as `push_steps` and `pull_steps`,
`power_law_detected` and `max_out_deg`. The `beta` argument of `run` is unused.

## KCORE — k-core decomposition

```cpp
sygraph::algorithms::KCORE kcore{G};
kcore.init();
auto details = kcore.run();                      // details.max_core is the degeneracy
std::vector<edge_t> cores = kcore.getCoreNumbers();
```

Peeling: for *k* = 1, 2, …, repeatedly removes the vertices of degree ≤ *k*, assigns them core number *k*, and
decrements the degrees of their neighbours. The graph should be **undirected**. Only `kcore_direction::push` is
implemented: the `pull` variant is a stub that never decrements the neighbours' degrees, so its core numbers are
wrong.

## Choosing parameters

- Algorithms use `workgroup_mapped` load balancing and `mlb` frontiers internally, which work well on most graphs.
- The graph's memory space (`device`, `shared`, `host`) has the biggest effect on performance after the algorithm
  itself: keep graphs in `device` memory when they fit.
- Build with `SYGRAPH_ENABLE_PROFILING=ON` for a per-kernel breakdown of an algorithm's run (see @ref configuration).
