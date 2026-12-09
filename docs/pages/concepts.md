# Core Concepts {#core_concepts}

[TOC]

SYgraph follows the *frontier-centric* model of GPU graph analytics: an algorithm is a loop that repeatedly applies
**operators** to a **frontier**, the set of vertices that are active in the current iteration. This page introduces the
building blocks and how they fit together.

```
          host                                  device
  ┌──────────────────────┐   build::fromCSR   ┌─────────────────────────────┐
  │ file ─▶ COO ─▶ CSR   │ ─────────────────▶ │ Graph (CSR + inverse CSR)   │
  └──────────────────────┘                    │                             │
                                              │  in frontier ──operator──▶  │
                                              │       ▲        out frontier │
                                              │       └────── swap ─────────┘
                                              └─────────────────────────────┘
```

## Namespaces

| Namespace | Contents |
|-----------|----------|
| `sygraph::formats` | Host-side sparse formats: @ref sygraph::formats::CSR "CSR", @ref sygraph::formats::COO "COO". |
| `sygraph::io` | Readers and writers: `io::coo` (edge lists), `io::csr` (Matrix Market, CSR text, binary). |
| `sygraph::graph` | Device graph construction (`graph::build`), @ref sygraph::graph::Properties "Properties". |
| `sygraph::memory` | The `memory::space` enumeration. |
| `sygraph::frontier` | Frontier types, `makeFrontier`, `swap`. |
| `sygraph::operators` | `advance`, `filter`, `compute`, `intersection`, plus the `load_balancer` and `direction` enums. |
| `sygraph::algorithms` | Ready-made algorithms: BFS, SSSP, CC, BC, TC, PR, KCORE. |
| `sygraph::sync` | Device-side atomic helpers usable inside operator functors. |

Names inside a nested `detail` namespace are implementation details and may change without notice.

## Types

Graphs are parameterised by three types:

| Type | Role | Typical choice |
|------|------|----------------|
| `vertex_t` (`IndexT`) | Vertex identifier, column index of the CSR | `unsigned int` |
| `edge_t` (`OffsetT`) | Edge identifier, row offset of the CSR | `unsigned int` |
| `weight_t` (`ValueT`) | Edge weight | `float` |

The template parameters come in two orders:

- host formats and I/O put the weight first: `formats::CSR<ValueT, IndexT, OffsetT>`, `formats::COO<ValueT, IndexT, OffsetT>`
  and the `io::` readers;
- the graph layer follows vertex, edge, weight: `Graph<VertexT, EdgeT, WeightT>` and
  `GraphCSR<Space, IndexT, OffsetT, ValueT>`, and likewise for hypergraphs, `Hypergraph<VertexT, EdgeT, WeightT>` and
  `HypergraphCSR<Space, IndexT, OffsetT, ValueT>` (where `EdgeT` identifies pins).

You normally only write the first order: graph::build::fromCSR() deduces the graph types from the CSR.
Both formats expose the types they were built with as `value_t`, `index_t` and `offset_t`.

@warning Use the **same 32-bit unsigned type** for `IndexT` and `OffsetT`, e.g.
`formats::CSR<float, unsigned int, unsigned int>`. The device kernels address vertices and edges with 32-bit
integers, and building a device graph from a CSR whose index and offset types differ fails with a `static_assert`.
The defaults `types::index_t` and `types::offset_t` differ (`unsigned int` and `size_t`), so always spell out both
types.

## Graphs

### Host formats

A @ref sygraph::formats::CSR "formats::CSR" holds three host vectors:

- `row_offsets` (size *n* + 1): the out-edges of vertex *v* are the entries `[row_offsets[v], row_offsets[v+1])`;
- `column_indices` (size *m*): the destination of each edge;
- `values` (size *m*): the weight of each edge.

A @ref sygraph::formats::COO "formats::COO" is an edge list (`row_indices`, `column_indices`, `values`) and is the
easiest format to build by hand. Convert it with `io::csr::fromCOO`, which sorts each row by column. The
@ref io page lists every reader.

### Graph properties

@ref sygraph::graph::Properties "graph::Properties" describes the graph:

```cpp
sygraph::graph::Properties props;
props.directed = true;   // build an inverse (incoming-edge) CSR as well
props.weighted = true;   // informational: whether the weights are meaningful
```

The readers fill it for you when you pass a pointer (`fromMM(path, &props)`). `directed` matters: for a directed graph
the device graph also stores the **transposed** CSR, which pull-direction operators traverse. For an undirected graph
both directions are already in the CSR, so the inverse graph shares its storage.

### Device graphs and memory spaces

@ref sygraph::graph::build::fromCSR "graph::build::fromCSR" copies a CSR to SYCL USM memory and returns the graph
object every algorithm and operator works on:

```cpp
sycl::queue q{sycl::gpu_selector_v};
auto G = sygraph::graph::build::fromCSR<sygraph::memory::space::device>(q, csr, props);
```

The template argument picks where the graph lives:

| `memory::space` | Allocation | When to use |
|-----------------|------------|-------------|
| `device` | `sycl::malloc_device` | Default and fastest. A host copy of the CSR is kept, so host-side queries still work. |
| `shared` | `sycl::malloc_shared` | Graphs that should migrate on demand between host and device. Set `SYGRAPH_ENABLE_PREFETCH=ON` to prefetch at allocation. |
| `host` | `sycl::malloc_host` | Debugging, or graphs larger than device memory. Much slower. |

The graph object:

- is **move-only**: keep it as `auto G = ...` and pass it by reference;
- must not outlive its `sycl::queue`, and releases its device memory in its destructor;
- answers host-side queries: `getVertexCount()`, `getEdgeCount()`, `getDegree(v)`, `getFirstEdge(v)`,
  `getRowOffsets()`, `getColumnIndices()`, `getValues()`, `getProperties()`, `getQueue()`;
- exposes its types as `vertex_t`, `edge_t` and `weight_t`, e.g. `decltype(G)::edge_t`.

### The device view

Kernels cannot use the graph object itself. `G.getDeviceGraph()` returns a small, trivially copyable handle that
lambdas capture by value and call from device code:

```cpp
auto g = G.getDeviceGraph();
q.parallel_for(sycl::range<1>{G.getVertexCount()}, [=](sycl::id<1> v) {
  auto degree = g.getDegree(v);                    // out-degree
  for (auto it = g.begin(v); it != g.end(v); ++it) {
    auto neighbor = *it;                           // destination vertex
    auto edge = it.getIndex();                     // edge id
    auto weight = g.getEdgeWeight(edge);
  }
}).wait();
```

| Device-view method | Returns |
|--------------------|---------|
| `getVertexCount()`, `getEdgeCount()` | Graph size |
| `getDegree(v)` | Out-degree of `v` |
| `getFirstEdge(v)` | Edge id of the first out-edge of `v` |
| `begin(v)`, `end(v)` | Iterators over the neighbours of `v`; `*it` is the neighbour, `it.getIndex()` the edge id |
| `getDestinationVertex(e)`, `getSourceVertex(e)` | Endpoints of edge `e` (`getSourceVertex` uses a binary search) |
| `getEdgeWeight(e)` | Weight of edge `e` |
| `getIntersectionCount(u, v, f)` | Number of common neighbours of `u` and `v`, calling `f(w)` for each (rows must be sorted) |
| `getRowOffsets()`, `getColumnIndices()`, `getValues()` | Raw device pointers |

`getFirstEdge(v)` returns an edge id, not a vertex: the out-edges of `v` are
`[getFirstEdge(v), getFirstEdge(v) + getDegree(v))`, and its first neighbour is
`getDestinationVertex(getFirstEdge(v))`. In 2026.1.0 and earlier this method was called `getFirstNeighbor()`.

`G.getInverseDeviceGraph()` returns the same handle for the transposed graph (incoming edges).

## Frontiers

A frontier is a set of vertex ids stored on the device. Algorithms usually keep two: the **input** frontier holds the
vertices active in this iteration, and operators write the vertices activated for the next iteration into the
**output** frontier. Create them with `makeFrontier`, sized from the graph:

```cpp
using namespace sygraph::frontier;
auto in  = makeFrontier<frontier_view::vertex, frontier_type::mlb>(q, G);
auto out = makeFrontier<frontier_view::vertex, frontier_type::mlb>(q, G);
in.insert(source);
```

`frontier_type::mlb`, a multi-level bitmap, is the implementation to use. @ref frontiers covers both implementations
and the full frontier API.

## Operators

Operators are the parallel primitives. Each takes the graph, one or more frontiers and a user **functor** (usually a
lambda), launches one SYCL kernel, and returns a @ref sygraph::Event "sygraph::Event".

| Operator | Functor | Effect |
|----------|---------|--------|
| `advance::frontier` | `bool(src, dst, edge, weight)` | Visits the edges of the active vertices; `true` activates a vertex in the output frontier. |
| `advance::vertices` | `bool(src, dst, edge, weight)` | Same, over all the vertices of the graph. |
| `filter::external` | `bool(v)` | Copies to the output frontier the active vertices for which the functor returns `true`. |
| `filter::inplace` | `bool(v)` | Removes from the frontier the vertices for which the functor returns `true`. |
| `compute::execute` | `void(v)` | Runs the functor once per active vertex. |
| `compute::reduce` | `void(v, acc)` | Reduces a value over the active vertices. |
| `intersection::execute` | — | Intersects two frontiers. |

Because the functor's body is compiled into the operator's kernel, per-vertex and per-edge work is fused with
traversal: there is no separate kernel launch for "update the distances" after "visit the edges". @ref operators
documents each operator, its options and its constraints.

## Asynchrony and events

Operators submit work to the graph's queue and return immediately. Wait on the returned event before reading results
or reusing a frontier:

```cpp
auto e = sygraph::operators::advance::frontier<...>(G, in, out, functor);
e.waitAndThrow();   // waits, then rethrows asynchronous SYCL errors
```

@ref sygraph::Event "sygraph::Event" derives from `sycl::event`. Its `getRuntime()` method returns the kernel time in
milliseconds when the queue was created with `sycl::property::queue::enable_profiling()`.

Host-side frontier methods such as `empty()`, `size()`, `insert()` and `clear()` are blocking.

## Writing device code in functors

Functors run on the device, so the usual SYCL rules apply:

- capture by value (`[=]`). Capture USM pointers, the device graph view and device frontiers, never host containers
  or references;
- keep per-vertex state in USM arrays (`sycl::malloc_device`, `sycl::malloc_shared`);
- operators run functors concurrently, so concurrent updates to the same location need atomics. The
  `sygraph::sync` helpers wrap `sycl::atomic_ref` with relaxed ordering and device scope:

| Helper | Effect |
|--------|--------|
| `sync::atomicFetchAdd(ptr, val)` | `*ptr += val`; returns the old value |
| `sync::max(ptr, val)` | `*ptr = max(*ptr, val)`; returns the old value |
| `sync::min(ptr1, ptr2)` | `*ptr1 = min(*ptr1, *ptr2)`; returns the old `*ptr1` |
| `sync::cas(ptr, expected, desired)` | Compare-and-swap; returns `true` on success and updates `expected` on failure |
| `sync::load(ptr)`, `sync::store(ptr, val)` | Atomic load and store |
