# Operators {#operators}

[TOC]

Operators are SYgraph's parallel primitives. Each takes a graph, one or more frontiers and a functor, launches a SYCL
kernel on the graph's queue, and returns a @ref sygraph::Event "sygraph::Event". Algorithms are loops of operator
calls.

All examples on this page assume:

```cpp
#include <sygraph/sygraph.hpp>

namespace ops = sygraph::operators;
using sygraph::frontier::frontier_type;
using sygraph::frontier::frontier_view;
using ops::direction;
using ops::load_balancer;

auto in  = sygraph::frontier::makeFrontier<frontier_view::vertex, frontier_type::mlb>(q, G);
auto out = sygraph::frontier::makeFrontier<frontier_view::vertex, frontier_type::mlb>(q, G);
```

## Advance

Advance is the traversal operator. It visits the edges incident to a set of vertices and calls the functor once per
edge:

```cpp
bool functor(vertex_t src, vertex_t dst, edge_t edge, weight_t weight);
```

When the functor returns `true` and an output frontier is given, a vertex is inserted into the output frontier: `dst`
for a push advance, `src` for a pull advance (see @ref operators_direction "Direction").

### advance::frontier

```cpp
template<direction Direction, load_balancer Lb, frontier_view InView, frontier_view OutView, ...>
sygraph::Event frontier(GraphT& graph, Frontier& in, Frontier& out, LambdaT&& functor,
                        frontier_size_t expected_size = frontier::size::fetch_from_memory);
```

Visits the edges of the vertices active in `in`. The `Direction` template parameter can be omitted, and defaults to
`direction::push`.

```cpp
// Claim the unvisited neighbours of the frontier, as in BFS.
ops::advance::frontier<load_balancer::workgroup_mapped, frontier_view::vertex, frontier_view::vertex>(
    G, in, out, [=](auto src, auto dst, auto edge, auto weight) -> bool {
      vertex_t expected = unvisited;
      return sygraph::sync::cas(level + dst, expected, current_level + 1);
    }).waitAndThrow();
```

| Template parameter | Values |
|--------------------|--------|
| `Direction` | `push` (default), `pull`, `pull_all` |
| `Lb` | `workgroup_mapped`, `bucketing`, `subgroup_mapped`, `workitem_mapped`, `automatic` (see @ref operators_lb "Load balancing") |
| `InView` | `vertex` to use the input frontier, `graph` to process every vertex |
| `OutView` | `vertex` to fill the output frontier, `none` to discard the functor's result |

`expected_size` tells the operator how many work-groups to launch:

| Value | Meaning |
|-------|---------|
| `frontier::size::fetch_from_memory` (default) | Read the number of active bitmap words (or listed vertices, see below) from the device. Costs one small device-to-host copy. |
| `frontier::size::infer_from_device` | Launch one work-group per compute unit. The work-groups loop over the frontier, and no copy is needed. |
| `frontier::size::reuse_active_list` | Like `fetch_from_memory`, but skips rebuilding the input frontier's list of active words. Push only, `mlb` only. |
| a positive integer | Use this global size. |

When the input frontier **tracks its insertions** (`in.setTracking(true)`, see @ref frontiers), a push advance reads
its *vertex list* instead of its active words: one work-item per active vertex, no idle work-items on sparse frontiers,
and no list to rebuild before the launch. Vertices the advance inserts into a tracking output frontier are listed as
they are inserted, so the next level is ready without an extra pass. `workgroup_mapped`, `subgroup_mapped` and
`workitem_mapped` use the list; `bucketing` keeps using the active words.

Before it launches, the advance rebuilds the `mlb` input frontier's list of active words with
`computeActiveFrontier()` (see @ref frontiers). Another operator that reads the same frontier, such as
`compute::reduce`, rebuilds the same list. When such an operator ran on the frontier and nothing was inserted into it
since, pass `frontier::size::reuse_active_list` to skip the second rebuild:

```cpp
// The reduce builds the active list of `out`...
ops::compute::reduce<frontier_view::vertex, sycl::plus<size_t>>(G, out, degree, [=](auto v, auto& acc) { acc += g_dev.getDegree(v); })
    .waitAndThrow();
sygraph::frontier::swap(in, out);
out.clear();
// ...which, after the swap, is still current for `in`: the advance reuses it.
ops::advance::frontier<load_balancer::workgroup_mapped, frontier_view::vertex, frontier_view::vertex>(
    G, in, out, functor, sygraph::frontier::size::reuse_active_list);
```

The caller is responsible for the list being current: if elements were inserted after it was built, the advance misses
the words that were not in it. Hybrid BFS uses this when its direction heuristic, which reduces over the new frontier,
keeps the next step in push.

To visit edges without producing an output frontier, use the three-argument overload:

```cpp
ops::advance::frontier<load_balancer::workgroup_mapped, frontier_view::vertex>(
    G, in, [=](auto src, auto dst, auto edge, auto weight) {
      sygraph::sync::atomicFetchAdd(score + dst, weight);
      return false;
    });
```

### advance::vertices

Visits the out-edges of **every** vertex of the graph. No input frontier is needed:

```cpp
// Count each vertex's in-degree.
ops::advance::vertices<load_balancer::workgroup_mapped>(
    G, [=](auto src, auto dst, auto edge, auto weight) {
      sygraph::sync::atomicFetchAdd(in_degree + dst, 1u);
      return false;
    }).waitAndThrow();

// Same traversal, collecting the vertices for which the functor returns true.
ops::advance::vertices<load_balancer::workgroup_mapped, frontier_view::vertex>(G, out, functor);
```

`advance::vertices` always pushes. To pull over every vertex, use `advance::frontier` with
`InView = frontier_view::graph` (PageRank does this).

### Direction {#operators_direction}

| `direction` | Graph traversed | Vertices processed | Functor arguments | Inserted on `true` | Short-circuit |
|-------------|-----------------|--------------------|-------------------|--------------------|---------------|
| `push` | Out-edges (CSR) | Vertices **in** the frontier | `src` = active vertex, `dst` = out-neighbour | `dst` | No |
| `pull` | In-edges (inverse CSR) | Vertices **not in** the frontier | `src` = processed vertex, `dst` = in-neighbour that **is** in the frontier | `src` | Yes |
| `pull_all` | In-edges (inverse CSR) | Vertices **not in** the frontier | as for `pull` | `src` | No |

With `pull`, a vertex stops scanning its in-neighbours as soon as the functor returns `true` once. This suits BFS,
where one parent is enough. `pull_all` applies the functor to every valid in-neighbour, which suits accumulations such
as PageRank. With `InView = graph`, every vertex is processed and every in-neighbour is valid.

Pull is efficient when the frontier is large, because the many unvisited vertices each scan their in-edges, and
pushing would write the same destinations many times. Push is efficient when the frontier is small.
*Direction-optimising* algorithms (`BFS` and `PR` with `hybrid`) switch between the two at run time.

```cpp
// BFS pull step: an unvisited vertex adopts any in-neighbour on the current level.
ops::advance::frontier<direction::pull, load_balancer::workgroup_mapped,
                       frontier_view::vertex, frontier_view::vertex>(
    G, in, out, [=](auto v, auto parent, auto edge, auto weight) -> bool {
      if (dist[v] == unvisited && dist[parent] == iter) {
        dist[v] = iter + 1;
        return true;              // v joins the next frontier; stop scanning v's in-edges
      }
      return false;
    });
```

Pull requires:

- an `mlb` input frontier when `InView = vertex`. The bitmap frontier fails with a `static_assert`;
- a `workgroup_mapped` or `bucketing` load balancer;
- for directed graphs, `Properties::directed = true` at build time, so that the inverse CSR exists.

### Load balancing {#operators_lb}

Vertex degrees in real graphs are highly skewed. The load balancer decides how the edges of the active vertices are
spread over work-items:

| `load_balancer` | Strategy | Directions | Frontier |
|-----------------|----------|------------|----------|
| `workgroup_mapped` | A work-group takes a tile of active vertices, computes a prefix sum of their degrees, and its work-items split the resulting edges evenly. Balanced for any degree distribution. **Default choice.** | push, pull, pull_all | mlb |
| `bucketing` | Sorts the vertices of each tile into buckets by degree: very high degree vertices go to the whole work-group, medium ones to a sub-group, small ones to a single work-item. | push, pull, pull_all | mlb |
| `subgroup_mapped` | Each sub-group takes one vertex per work-item from the vertex list, computes a sub-group prefix sum of their degrees and splits the edges over its work-items. No work-group barriers: suits low-degree graphs such as road networks and meshes. | push only | mlb |
| `workitem_mapped` | One work-item per vertex of the vertex list visits all its edges. Simplest, but unbalanced on skewed graphs. | push only | mlb |
| `automatic` | `subgroup_mapped` for push advances over an mlb frontier when the graph's average degree is below `automatic_degree_threshold` (8), `workgroup_mapped` otherwise. | push, pull, pull_all | mlb |

Most built-in algorithms use `workgroup_mapped`; the push BFS uses `automatic`. Try `bucketing` on graphs whose degree
distribution is extremely skewed.

### advance::traverse and advance::traverseAsync {#operators_traverse}

```cpp
TraverseResult traverse<Lb = workgroup_mapped>(GraphT& graph, Frontier& frontier, LambdaT&& functor,
                                                const TraverseOptions& options = {});
TraverseResult traverseAsync<Lb = workgroup_mapped>(GraphT& graph, Frontier& frontier, LambdaT&& functor,
                                                     const AsyncTraverseOptions& options = {});
```

Both expand `frontier` level by level until it is empty: the loop of a push BFS, written once. Level `l + 1` holds
the vertices `dst` for which the functor returned true while expanding level `l`. The functor may take a fifth
argument, a `TraversalContext`, whose `level()` is the level being expanded:

```cpp
auto result = ops::advance::traverse(G, frontier, [=](auto src, auto dst, auto edge, auto weight, auto ctx) -> bool {
  if (distances[dst] != unvisited) { return false; }
  distances[dst] = ctx.level() + 1;
  return true;
});
// result.levels: number of non-empty levels expanded.
```

**`traverse`** is the plain loop: one bitmap advance per level, then a host synchronisation to check whether the
frontier is empty. It suits graphs with a few large levels, such as scale-free graphs. `TraverseOptions` has one
field, `max_levels`.

**`traverseAsync`** is built for high-diameter graphs (road networks, meshes), whose thousands of small levels are
dominated by fixed per-level costs. "Async" refers to the host: the levels still run one after the other on the device,
but the host does not wait for each of them.

- The frontiers track their insertions, so the next level's vertex list is built during the advance, work-items map to
  listed vertices, and the expanded frontier is reset word by word, at a cost proportional to its size.
- Emptiness is checked every `check_every` levels (one host synchronisation per check).
- Frontiers of at most `fused_threshold` vertices run in **fused mode**: a single work-group expands level after level
  in one launch, keeping the frontier in local memory, until the frontier grows past the threshold.

On scale-free graphs, listing the millions of vertices inserted by the middle levels costs more than it saves: use
`traverse` there. `traverseAsync` does not support `bucketing`.

| `AsyncTraverseOptions` field | Default | Meaning |
|------------------------------|---------|---------|
| `check_every` | 4 | Levels between two emptiness checks. Levels run after the frontier became empty do no work. |
| `max_levels` | unlimited | Stop after this many levels. |
| `fused` | true | Enable fused mode. |
| `fused_threshold` | 0 (auto: 4 × work-group size, capped by local memory) | Largest frontier expanded in fused mode. |

Use an in-order queue (`sycl::property::queue::in_order{}`) with `traverseAsync`: on an out-of-order queue, it waits
for every command before submitting the next.

## Filter

Filter operators select vertices of a frontier with a predicate `bool(vertex_t v)`.

### filter::external

```cpp
sygraph::Event external(GraphT& graph, const Frontier& in, Frontier& out, LambdaT&& predicate);
```

Clears `out`, then inserts every active vertex of `in` for which the predicate returns `true`. `in` is not modified.

```cpp
// Keep only the vertices not yet visited in this iteration (SSSP uses this to deduplicate).
// Note: `out` is the input here.
ops::filter::external(G, out, in, [=](auto v) -> bool {
  if (visited[v] == iter) return false;
  visited[v] = iter;
  return true;
}).waitAndThrow();
```

### filter::inplace

```cpp
sygraph::Event inplace(GraphT& graph, const Frontier& frontier, LambdaT&& predicate);
```

Removes from the frontier every vertex for which the predicate returns `true`.

@warning The two filters have **opposite** semantics: `external` *keeps* the vertices that satisfy the predicate,
`inplace` *removes* them.

```cpp
// Drop the vertices without out-edges: they would add no work to the next advance.
auto g = G.getDeviceGraph();
ops::filter::inplace(G, frontier, [=](auto v) { return g.getDegree(v) == 0; }).waitAndThrow();
```

## Compute

Compute operators run a functor over the active vertices of a frontier, without touching edges. Both need an `mlb`
frontier and `frontier_view::vertex`.

### compute::execute

```cpp
template<frontier_view FW, ...>
sygraph::Event execute(GraphT& graph, const Frontier& frontier, LambdaT&& functor);
```

Calls `functor(v)` once for each active vertex `v`:

```cpp
// Peel the frontier (K-core): mark its vertices as removed and record their core number.
ops::compute::execute<frontier_view::vertex>(G, in, [=](auto v) {
  removed[v] = 1;
  core[v] = k;
}).waitAndThrow();
```

### compute::reduce

```cpp
template<frontier_view FW, typename ReductionOperator, ...>
sygraph::Event reduce(GraphT& graph, const Frontier& frontier, R& accumulator, LambdaT&& functor);
```

Reduces over the active vertices with a SYCL reduction. `ReductionOperator` is one of `sycl::plus<R>`,
`sycl::multiplies<R>`, `sycl::minimum<R>` or `sycl::maximum<R>`. The functor receives the vertex and a SYCL reducer,
and contributes with `acc.combine(x)` (or `acc += x` for `plus`). The initial value of `accumulator` takes part in
the reduction, and it holds the result after the event completes.

```cpp
// Total out-degree of the frontier (hybrid BFS uses this to choose between push and pull).
auto g = G.getDeviceGraph();
size_t frontier_edges = 0;
ops::compute::reduce<frontier_view::vertex, sycl::plus<size_t>>(
    G, in, frontier_edges, [=](auto v, auto& acc) { acc += g.getDegree(v); }).waitAndThrow();

// Largest active vertex id.
uint32_t max_id = 0;
ops::compute::reduce<frontier_view::vertex, sycl::maximum<uint32_t>>(
    G, in, max_id, [](auto v, auto& acc) { acc.combine(v); }).waitAndThrow();
```

## Intersection

```cpp
sygraph::Event intersection::execute(GraphT& graph, const Frontier& in1, const Frontier& in2,
                                     Frontier& out, LambdaT&& functor);
```

Writes `in1 ∩ in2` into `out`. The functor is currently not called. This operator is implemented only for the
deprecated `bitmap` frontier, and throws `std::runtime_error` for other frontier types. With `mlb` frontiers, compute
the same result with the host-side methods:

```cpp
out.clear();
out.merge(in1);
out.intersect(in2);
```

To intersect *adjacency lists*, as in triangle counting, call `getIntersectionCount(u, v, f)` on the device graph view
inside an advance functor.

## Summary of constraints

| Operator | Frontier type | Notes |
|----------|---------------|-------|
| `advance::frontier` (push) | mlb (or bitmap with `workgroup_mapped`, `bucketing`) | `reuse_active_list` with mlb only; `subgroup_mapped`, `workitem_mapped` need mlb |
| `advance::traverse`, `advance::traverseAsync` | mlb | push only; `traverseAsync` without `bucketing` |
| `advance::frontier` (pull, pull_all) | mlb | `workgroup_mapped` or `bucketing` only; no `reuse_active_list` |
| `advance::vertices` | — (output: mlb) | push only; `workgroup_mapped` or `bucketing` |
| `filter::external`, `filter::inplace` | mlb | |
| `compute::execute`, `compute::reduce` | mlb | `frontier_view::vertex` only, default `expected_size` only |
| `intersection::execute` | bitmap | functor ignored |

## Fusing work into operators

Because the functor body is compiled into the operator's kernel, put as much per-element work as possible inside it.
In SSSP, the relaxation is the advance functor:

```cpp
ops::advance::frontier<load_balancer::workgroup_mapped, frontier_view::vertex, frontier_view::vertex>(
    G, in, out, [=](auto src, auto dst, auto edge, auto weight) -> bool {
      weight_t candidate = sygraph::sync::load(dist + src) + weight;
      weight_t previous  = sygraph::sync::min(dist + dst, &candidate);   // atomic min
      return candidate < previous;                                      // improved: dst is active next
    });
```

One kernel traverses the edges, updates the distances and builds the next frontier.
