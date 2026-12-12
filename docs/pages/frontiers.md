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

### Vertex list and tracking

On sparse frontiers, as in road networks, most bits of an active word are zero, so most of its work-items have nothing
to do. An MLB frontier can therefore also keep a **vertex list**: a flat array of its elements.

- `setTracking(true)` makes every `insert()` that adds a new element also append it to the list (one atomic per new
  element, and insert() then waits for the word's previous value, like `tryInsert()`). The list is allocated on first use, 4 bytes per element of the frontier's range.
- While the list is current (`isVertexListCurrent()`), push advances map one work-item to each listed vertex, and
  `clear()` resets only the words holding listed vertices.
- `buildVertexList()` builds the list from the bitmap; `prepareVertexList()` does so only when the list is not current.
  `merge()` and `loadState()` make it stale until the next `clear()` or build.
- After `remove()`, the list may still hold the removed element: operators check membership, so this is harmless.

- `listedCount()` returns the number of listed elements with a 4-byte copy instead of a scan of the bitmap. It is
  exact while only insertions happened since the last clear, so `listedCount() == 0` can replace `empty()` in a push
  loop (see @ref operators_sparse_loop).

## Host-side API

These methods are called from host code. Each one launches a small kernel and **blocks** until it finishes.

| Method | Effect |
|--------|--------|
| `insert(v)` | Activates `v` |
| `remove(v)` | Deactivates `v` |
| `check(v)` | Returns whether `v` is active |
| `empty()` | Returns `true` if no element is active |
| `size()` | Number of active elements (a population count) |
| `clear()` | Deactivates every element (only the listed words when the vertex list is current) |
| `clearAsync()` | Like `clear()`, without waiting: returns an event |
| `setTracking(on)` / `isTracking()` | Append new elements to the vertex list (see above) |
| `buildVertexList()` / `prepareVertexList()` | Build the vertex list (always / only if not current); non-blocking |
| `listedCount()` | Number of listed elements (needs a current vertex list) |
| `merge(other)` | Union: `this ∪= other` |
| `intersect(other)` | Intersection: `this ∩= other` |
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
| `insert(v)` | Activates `v` (fire-and-forget atomics); while tracking, lists it if new |
| `tryInsert(v)` | Activates `v` and returns whether it was not active before; slower than `insert` on dense frontiers |
| `remove(v)` | Deactivates `v` |
| `check(v)` | Returns whether `v` is active |
| `set(v, value)` | `insert` or `remove` depending on `value` |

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
