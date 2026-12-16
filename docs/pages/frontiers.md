# Frontiers {#frontiers}

[TOC]

A frontier is the device-resident set of vertices an algorithm works on in one iteration. This page describes the
frontier implementations, how to create and manipulate frontiers from the host and from device code, and the
patterns algorithms use with them.

## Creating a frontier

```cpp
#include <sygraph/sygraph.hpp>
using namespace sygraph::frontier;

auto f = makeFrontier<frontier_view::vertex, frontier_type::mlb>(q, G);
```

@ref sygraph::frontier::makeFrontier "makeFrontier<View, Type>(queue, graph)" sizes the frontier from the graph:

| `frontier_view` | Frontier size | Element type |
|-----------------|---------------|--------------|
| `vertex` | `G.getVertexCount()` | `GraphT::vertex_t` |
| `edge` | `G.getEdgeCount()` | `GraphT::edge_t` |

You can also construct one directly with `Frontier<T, Type>(queue, num_elements)`. Frontiers are move-only and free
their device memory when destroyed.

The other two `frontier_view` values are only used as operator parameters: `graph` means "every vertex of the graph,
no frontier", and `none` means "no output frontier".

## Implementations

| `frontier_type` | Status | Description |
|-----------------|--------|-------------|
| `mlb` (default) | **Recommended** | Multi-level bitmap. Supported by every operator except `intersection`. |
| `sparse` | For high-diameter graphs | List of the elements plus a flat bitmap. Per-level costs proportional to the frontier. Push `advance`, `filter::external`, `filter::split` and `compute`; no `remove`, so no `filter::inplace`. |
| `bitmap` | Deprecated | Single-level bitmap. Required only by `intersection::execute`. |

### How the multi-level bitmap works

Level 0 is a plain bitmap with one bit per vertex, packed into words of `BITMAP_SIZE` bits (32 or 64). Level 1 has
one bit per level-0 word, set when a vertex is inserted into that word. Removals only clear the level-0 bit, so level 1
may also mark words that have become empty; `clear()` resets both levels.

Before an operator runs, `computeActiveFrontier()` scans level 1 and writes the indices of the marked level-0 words
into a compact *offsets* array. The operator kernel then launches one group of `BITMAP_SIZE` work-items per marked
word, instead of one work-item per vertex. Sparse frontiers, typical of the first and last BFS iterations, cost work
proportional to the number of active words, not to the size of the graph. Operators call `computeActiveFrontier()`
themselves; you don't need to. If two operators read the same frontier in a row, the push advance can reuse the list
the first one built instead of rebuilding it: see `frontier::size::reuse_active_list` in @ref operators.

Because a word maps to a sub-group, `BITMAP_SIZE` should equal the device's sub-group size (see
@ref configuration).

### How the sparse frontier works

On high-diameter graphs such as road networks, a BFS runs thousands of levels of a few hundred vertices each. With a
bitmap frontier, every level then pays costs that grow with the graph, not with the frontier: `empty()` scans the
bitmap, `clear()` writes all of it, and the advance launches one work-item per bit of each active word, most of them
idle. The `sparse` frontier keeps a **list** of its elements next to a flat bitmap:

- `insert(v)` sets `v`'s bit with an atomic fetch-or and, if the bit was not set, appends `v` to the list. The bitmap
  only deduplicates: each element is listed once. On the device, `insert` returns whether `v` was added.
- A push advance launches one work-item per listed element; filters and compute operators stride over the list.
- `size()` and `empty()` read the list counter (one 4-byte copy).
- `clear()` resets only the bitmap words of the listed elements, then the counter; `clearAsync()` does the same
  without waiting.

On scale-free graphs, whose middle levels insert millions of vertices, listing every insert costs more than it saves:
use `mlb` there. The push BFS and both SSSP algorithms pick the frontier type by the graph's average degree.

Frontier types can be mixed where an operator only inserts into its output: e.g. a push advance or a
`filter::external` can read a `sparse` frontier and write into an `mlb` one, and `filter::split` can write its two
outputs into frontiers of different types. The device views of all frontier types satisfy
`sygraph::frontier::ElementFrontierDevice` (`insert(v)` and `check(v)`).

### Set operations

`merge` (union), `intersect` and `subtract` (difference) exist as members, between two frontiers of the same type,
and as free functions in `sygraph/frontier/set_operations.hpp`, between frontiers of any two types:

```cpp
mlb_a.merge(mlb_b).wait();                                    // word-level, same type
sygraph::frontier::merge(mlb_frontier, sparse_frontier);      // mlb ∪= sparse
sygraph::frontier::intersect(mlb_frontier, sparse_frontier);  // mlb ∩= sparse
sygraph::frontier::subtract(mlb_frontier, sparse_frontier);   // mlb \= sparse
```

All of them modify the first frontier, leave the second unchanged, **do not wait**, and return an event. The free
functions call the member when both frontiers have the same type; otherwise one kernel walks the elements of a
frontier (its list for a sparse frontier, its level-0 words otherwise). Sparse frontiers cannot remove elements, so
they cannot be the destination of `intersect` or `subtract`.

## Host-side API

These methods are called from host code. Each one launches a small kernel; except where noted, it **blocks** until it finishes.

| Method | Effect |
|--------|--------|
| `insert(v)` | Activates `v` |
| `remove(v)` | Deactivates `v` (not on `sparse`) |
| `check(v)` | Returns whether `v` is active |
| `empty()` | Returns `true` if no element is active |
| `size()` | Number of active elements (a population count; on `sparse`, the list counter) |
| `clear()` | Deactivates every element |
| `merge(other)` | Union: `this ∪= other`. Non-blocking: returns an event |
| `intersect(other)` | Intersection: `this ∩= other`. Non-blocking: returns an event |
| `subtract(other)` | Difference: `this \= other`. Non-blocking: returns an event |
| `saveState()` / `loadState(state)` | Snapshots the bitmap and restores it later (see below) |
| `getDeviceFrontier()` | Returns the device view, for use inside kernels |
| `getNumElems()` | Capacity of the frontier |

`sygraph::frontier::swap(a, b)` exchanges two frontiers in constant time by swapping their device pointers. It is the
standard way to turn the output of one iteration into the input of the next:

```cpp
while (!in.empty()) {
  advance(...in, out...);
  sygraph::frontier::swap(in, out);
  out.clear();
}
```

@note `insert()` from the host costs one kernel launch per call. To activate many vertices, do it from a kernel with
the device view.

## Device-side API

`getDeviceFrontier()` returns a lightweight handle that kernels capture by value. Its methods are thread-safe: they
use atomic operations on the bitmap words.

| Method | Effect |
|--------|--------|
| `insert(v)` | Activates `v` (on `sparse`, returns whether `v` was added) |
| `remove(v)` | Deactivates `v` (not on `sparse`) |
| `check(v)` | Returns whether `v` is active |
| `set(v, value)` | `insert` or `remove` depending on `value` (not on `sparse`) |

Example: activate every vertex whose degree is at most `k` in one kernel (the K-core algorithm uses this pattern):

```cpp
auto frontier_dev = in.getDeviceFrontier();
auto g = G.getDeviceGraph();
q.parallel_for(sycl::range<1>{G.getVertexCount()}, [=](sycl::id<1> i) {
  if (g.getDegree(i[0]) <= k) { frontier_dev.insert(i[0]); }
}).wait();
```

## Saving and restoring frontiers

Algorithms that walk the BFS levels backwards, such as betweenness centrality, keep a snapshot of every level's
frontier:

```cpp
using state_t = decltype(in)::frontier_state_type;
std::vector<state_t> levels;

// Forward sweep.
while (!in.empty()) {
  /* advance in -> out */
  levels.push_back(out.saveState());
  sygraph::frontier::swap(in, out);
  out.clear();
}

// Backward sweep, deepest level first.
while (!levels.empty()) {
  in.loadState(levels.back());
  levels.pop_back();
  /* advance over in */
}
```

A snapshot is a host-side copy of every bitmap level, so each one costs `O(n / 8)` bytes of host memory.
