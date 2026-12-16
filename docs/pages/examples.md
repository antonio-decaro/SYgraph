# Examples {#examples_page}

[TOC]

This page collects complete programs that use SYgraph. They range from running the built-in algorithms to writing new
algorithms with the operators. Every program compiles as-is (see @ref getting_started for the compiler flags) and
runs on any SYCL GPU.

| Example | Shows |
|---------|-------|
| @ref ex_quickstart "1. Quickstart" | Loading a graph and running the built-in algorithms |
| @ref ex_file "2. Loading a dataset and timing an algorithm" | Matrix Market and binary input, direction-optimising BFS, timing |
| @ref ex_custom_bfs "3. Writing your own algorithm: BFS" | `advance`, `filter`, `compute::reduce`, frontier swapping |
| @ref ex_khop "4. Multi-source k-hop neighbourhood" | Seeding a frontier from a kernel, `merge`, `size` |
| @ref ex_aggregate "5. Neighbour aggregation with pull" | `pull_all` over the whole graph, the inverse graph |
| @ref ex_bc "6. Approximate betweenness centrality" | Calling an algorithm repeatedly and combining results |
| @ref ex_cli "7. The bundled command-line examples" | The executables built with `SYGRAPH_BUILD_EXAMPLES=ON` |

## 1. Quickstart {#ex_quickstart}

This program reads a graph (a Matrix Market file if one is given, otherwise a small graph embedded in the code),
uploads it to the GPU, and runs BFS, SSSP, connected components, triangle counting and PageRank.

```cpp
// Quickstart: load a graph, move it to the GPU and run the built-in algorithms.
//
// Usage: quickstart [graph.mtx]
// Without arguments a small undirected graph embedded in this file is used.

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include <sycl/sycl.hpp>
#include <sygraph/sygraph.hpp>

// Vertex ids and edge offsets share one 32-bit type; edge weights are floats.
using vertex_t = unsigned int;
using weight_t = float;

// A small undirected, weighted graph in the SYgraph COO text format:
// a header "n n m" followed by one "u v [w]" line per edge (0-based ids).
//
//      0 --- 1
//      |   / |
//      |  /  |
//      2 --- 3 --- 4      5 (isolated)
constexpr const char* example_graph = R"(% 6 vertices, 6 edges
6 6 6
0 1 1.0
0 2 4.0
1 2 2.0
1 3 5.0
2 3 1.0
3 4 3.0
)";

int main(int argc, char** argv) {
  // 1. Read the graph on the host, as a CSR matrix.
  sygraph::graph::Properties properties;
  sygraph::formats::CSR<weight_t, vertex_t, vertex_t> csr;
  if (argc > 1) {
    csr = sygraph::io::csr::fromMM<weight_t, vertex_t, vertex_t>(std::string{argv[1]}, &properties);
  } else {
    std::istringstream input{example_graph};
    auto coo = sygraph::io::coo::fromCOO<weight_t, vertex_t, vertex_t>(input, /*undirected=*/true, &properties);
    csr = sygraph::io::csr::fromCOO(coo);
  }

  // 2. Pick a device and upload the graph to its memory.
  sycl::queue q{sycl::gpu_selector_v};
  std::cout << "Device: " << q.get_device().get_info<sycl::info::device::name>() << "\n";

  auto G = sygraph::graph::build::fromCSR<sygraph::memory::space::device>(q, csr, properties);
  std::cout << "Vertices: " << G.getVertexCount() << ", edges: " << G.getEdgeCount()
            << (properties.directed ? " (directed)" : " (undirected)") << "\n\n";

  const vertex_t source = 0;

  // 3. Breadth-first search: hop distance and parent of every vertex.
  sygraph::algorithms::BFS bfs{G};
  bfs.init(source);
  auto bfs_details = bfs.run(sygraph::algorithms::bfs_direction::push);
  auto hops = bfs.getDistances();
  auto parents = bfs.getParents();
  std::cout << "BFS from " << source << " (" << bfs_details.iterations << " iterations)\n";
  for (size_t v = 0; v < hops.size(); ++v) {
    if (hops[v] == G.getVertexCount() + 1) {
      std::cout << "  vertex " << v << ": unreachable\n";
    } else {
      std::cout << "  vertex " << v << ": " << hops[v] << " hops, parent " << static_cast<int>(parents[v]) << "\n";
    }
  }

  // 4. Single-source shortest paths over the edge weights.
  sygraph::algorithms::SSSP_BellmanFord sssp{G};
  sssp.init(source);
  sssp.run();
  auto distances = sssp.getDistances();
  std::cout << "\nSSSP from " << source << "\n";
  for (size_t v = 0; v < distances.size(); ++v) {
    std::cout << "  vertex " << v << ": ";
    if (distances[v] == decltype(sssp)::unreachable()) {
      std::cout << "unreachable\n";
    } else {
      std::cout << distances[v] << "\n";
    }
  }

  // 5. Connected components: vertices of the same component share a label.
  sygraph::algorithms::CC cc{G};
  cc.init(source);
  cc.run();
  auto labels = cc.getLabels();
  std::cout << "\nConnected components\n";
  for (size_t v = 0; v < labels.size(); ++v) { std::cout << "  vertex " << v << ": component " << labels[v] << "\n"; }

  // 6. Triangle counting.
  sygraph::algorithms::TC tc{G};
  tc.init();
  tc.run();
  std::cout << "\nTriangles: " << tc.getNumTriangles() << "\n";

  // 7. PageRank.
  sygraph::algorithms::PR pr{G};
  pr.init();
  auto pr_details = pr.run(sygraph::algorithms::pr_direction::push, /*damping=*/0.85f, /*epsilon=*/1e-6f, /*max_iter=*/100);
  auto ranks = pr.getRanks();
  std::cout << "\nPageRank (" << pr_details.iterations << " iterations)\n";
  for (size_t v = 0; v < ranks.size(); ++v) { std::cout << "  vertex " << v << ": " << ranks[v] << "\n"; }

  return 0;
}
```

Output for the embedded graph:

```
Device: NVIDIA A100-SXM4-80GB
Vertices: 6, edges: 12 (undirected)

BFS from 0 (4 iterations)
  vertex 0: 0 hops, parent -1
  vertex 1: 1 hops, parent 0
  vertex 2: 1 hops, parent 0
  vertex 3: 2 hops, parent 1
  vertex 4: 3 hops, parent 3
  vertex 5: unreachable

SSSP from 0
  vertex 0: 0
  vertex 1: 1
  vertex 2: 3
  vertex 3: 4
  vertex 4: 7
  vertex 5: unreachable

Connected components
  vertex 0: component 4
  ...
  vertex 5: component 5

Triangles: 2

PageRank (27 iterations)
  vertex 0: 0.161209
  ...
```

The undirected graph has 6 edges but reports 12, because every undirected edge is stored once in each direction.

## 2. Loading a dataset and timing an algorithm {#ex_file}

Real datasets come as Matrix Market files. Parsing text is slow for large graphs, so this program caches a binary copy
next to the input file and loads the cache on later runs. It then times push-only and direction-optimising BFS from
the same source.

```cpp
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include <sycl/sycl.hpp>
#include <sygraph/sygraph.hpp>

using vertex_t = unsigned int;
using weight_t = float;
using csr_t = sygraph::formats::CSR<weight_t, vertex_t, vertex_t>;

// Loads "graph.mtx", using "graph.mtx.bin" as a cache when it exists.
csr_t loadGraph(const std::string& path, sygraph::graph::Properties& props) {
  const std::string cache = path + ".bin";
  if (std::filesystem::exists(cache)) {
    std::ifstream in(cache, std::ios::binary);
    return sygraph::io::csr::fromBinary<weight_t, vertex_t, vertex_t>(in, &props);
  }
  auto csr = sygraph::io::csr::fromMM<weight_t, vertex_t, vertex_t>(path, &props);
  std::ofstream out(cache, std::ios::binary);
  sygraph::io::csr::toBinary(csr, out, props);
  return csr;
}

template<typename GraphT>
void timeBfs(GraphT& G, vertex_t source, sygraph::algorithms::bfs_direction direction, const char* name) {
  sygraph::algorithms::BFS bfs{G};
  bfs.init(source);  // allocation and initialisation are not timed

  auto start = std::chrono::steady_clock::now();
  auto details = bfs.run(direction, /*alpha=*/15.0f, /*beta=*/24.0f);
  auto stop = std::chrono::steady_clock::now();

  auto dist = bfs.getDistances();
  size_t reached = 0;
  for (auto d : dist) { reached += (d != G.getVertexCount() + 1) ? 1 : 0; }

  std::cout << name << ": " << std::chrono::duration<double, std::milli>(stop - start).count() << " ms, "
            << details.iterations << " levels (" << details.push_steps.size() << " push, " << details.pull_steps.size()
            << " pull), " << reached << " vertices reached\n";
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0] << " graph.mtx [source]\n";
    return 1;
  }
  const vertex_t source = argc > 2 ? static_cast<vertex_t>(std::stoul(argv[2])) : 0;

  sygraph::graph::Properties props;
  auto csr = loadGraph(argv[1], props);

  sycl::queue q{sycl::gpu_selector_v};
  auto G = sygraph::graph::build::fromCSR<sygraph::memory::space::device>(q, csr, props);
  std::cout << G.getVertexCount() << " vertices, " << G.getEdgeCount() << " edges\n";

  // The first run includes JIT compilation of the kernels: warm up before timing.
  timeBfs(G, source, sygraph::algorithms::bfs_direction::push, "warm-up");
  timeBfs(G, source, sygraph::algorithms::bfs_direction::push, "push  ");
  timeBfs(G, source, sygraph::algorithms::bfs_direction::hybrid, "hybrid");
  return 0;
}
```

```bash
./bfs_timing datasets/hollywood-2009/hollywood-2009.mtx 0
```

Example output on a synthetic graph with 200,000 vertices and 4 million edges, on an A100:

```
200000 vertices, 4000000 edges
warm-up: 2.69421 ms, 4 levels (4 push, 0 pull), 200000 vertices reached
push  : 2.22757 ms, 4 levels (4 push, 0 pull), 200000 vertices reached
hybrid: 3.68488 ms, 4 levels (1 push, 3 pull), 200000 vertices reached
```

Whether direction optimisation pays off depends on the graph: compare both modes on your data, and tune `alpha` and
`beta`. The warm-up run matters, because the first launch of each kernel includes just-in-time compilation unless
you compile ahead of time with `-fsycl-targets`.

## 3. Writing your own algorithm: BFS {#ex_custom_bfs}

This example re-implements breadth-first search with the operators, as a template for new algorithms. Each iteration
measures the work of the level with `compute::reduce`, expands the frontier with `advance`, and prunes the new
frontier with `filter::inplace`. The result is checked against the library's own BFS.

```cpp
// Writing your own algorithm: a level-synchronous BFS built from SYgraph's operators.
//
// Each iteration:
//   1. compute::reduce - sums the out-degrees of the frontier (the work of this level);
//   2. advance         - visits the out-edges of the frontier and claims unvisited neighbours;
//   3. filter::inplace - drops the claimed vertices that have no out-edges, which would add no work;
//   4. swap            - the output frontier becomes the next input frontier.
//
// The result is checked against the library's own BFS.
//
// Usage: custom_bfs [graph.mtx] [source]
// Without arguments a generated grid graph is used.

#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>
#include <sygraph/sygraph.hpp>

using vertex_t = unsigned int;
using weight_t = float;

// Builds an undirected rows x cols grid as a COO list.
sygraph::formats::COO<weight_t, vertex_t, vertex_t> makeGrid(vertex_t rows, vertex_t cols) {
  std::vector<vertex_t> src;
  std::vector<vertex_t> dst;
  auto add = [&](vertex_t u, vertex_t v) {
    src.push_back(u);
    dst.push_back(v);
    src.push_back(v);
    dst.push_back(u);
  };
  for (vertex_t r = 0; r < rows; ++r) {
    for (vertex_t c = 0; c < cols; ++c) {
      const vertex_t v = r * cols + c;
      if (c + 1 < cols) { add(v, v + 1); }
      if (r + 1 < rows) { add(v, v + cols); }
    }
  }
  std::vector<weight_t> weights(src.size(), 1.0f);
  return {src, dst, weights, static_cast<size_t>(rows) * cols};
}

int main(int argc, char** argv) {
  namespace frontier = sygraph::frontier;
  namespace operators = sygraph::operators;
  using frontier::frontier_type;
  using frontier::frontier_view;
  using operators::load_balancer;

  // Load the graph.
  sygraph::graph::Properties properties;
  sygraph::formats::CSR<weight_t, vertex_t, vertex_t> csr;
  if (argc > 1) {
    csr = sygraph::io::csr::fromMM<weight_t, vertex_t, vertex_t>(std::string{argv[1]}, &properties);
  } else {
    csr = sygraph::io::csr::fromCOO(makeGrid(64, 64));
    properties.directed = false;
  }
  const vertex_t source = argc > 2 ? static_cast<vertex_t>(std::stoul(argv[2])) : 0;

  sycl::queue q{sycl::gpu_selector_v};
  auto G = sygraph::graph::build::fromCSR<sygraph::memory::space::device>(q, csr, properties);
  const size_t n = G.getVertexCount();

  // Per-vertex state lives in device memory (USM). Kernels capture the raw pointer by value.
  constexpr vertex_t unvisited = std::numeric_limits<vertex_t>::max();
  vertex_t* level = sycl::malloc_device<vertex_t>(n, q);
  q.fill(level, unvisited, n).wait();
  q.fill(level + source, vertex_t{0}, 1).wait();

  // Two vertex frontiers (multi-level bitmaps), one per side of the iteration.
  auto in = frontier::makeFrontier<frontier_view::vertex, frontier_type::mlb>(q, G);
  auto out = frontier::makeFrontier<frontier_view::vertex, frontier_type::mlb>(q, G);
  in.insert(source);

  // The device view of the graph is a small, trivially copyable handle that kernels can capture.
  auto graph_dev = G.getDeviceGraph();

  vertex_t iteration = 0;
  while (!in.empty()) {
    // 1. Reduction over the frontier: total out-degree, i.e. the edges this level will visit.
    size_t level_edges = 0;
    operators::compute::reduce<frontier_view::vertex, sycl::plus<size_t>>(
        G, in, level_edges, [=](auto v, auto& sum) { sum += graph_dev.getDegree(v); })
        .waitAndThrow();
    std::cout << "level " << iteration << ": " << in.size() << " vertices, " << level_edges << " edges\n";

    // 2. Advance: the functor runs once per (src, dst) edge leaving the frontier.
    //    Returning true inserts dst into the output frontier.
    const vertex_t next = iteration + 1;
    operators::advance::frontier<load_balancer::workgroup_mapped, frontier_view::vertex, frontier_view::vertex>(
        G, in, out, [=](auto src, auto dst, auto edge, auto weight) -> bool {
          vertex_t expected = unvisited;
          // Several sources can reach dst in the same level: only the first one claims it.
          return sygraph::sync::cas(level + dst, expected, next);
        })
        .waitAndThrow();

    // 3. Filter: in-place removes the elements for which the predicate returns true.
    operators::filter::inplace(G, out, [=](auto v) -> bool { return graph_dev.getDegree(v) == 0; }).waitAndThrow();

    // 4. The output becomes the next input; the old input is cleared and reused.
    frontier::swap(in, out);
    out.clear();
    ++iteration;
  }

  std::vector<vertex_t> levels(n);
  q.copy(level, levels.data(), n).wait();
  sycl::free(level, q);

  // Validate against the built-in BFS, which marks unreached vertices with n + 1.
  sygraph::algorithms::BFS bfs{G};
  bfs.init(source);
  bfs.run();
  auto reference = bfs.getDistances();

  size_t mismatches = 0;
  size_t reached = 0;
  for (size_t v = 0; v < n; ++v) {
    const bool custom_reached = levels[v] != unvisited;
    const bool ref_reached = reference[v] != n + 1;
    reached += custom_reached ? 1 : 0;
    if (custom_reached != ref_reached || (custom_reached && levels[v] != reference[v])) { ++mismatches; }
  }
  std::cout << "reached " << reached << " of " << n << " vertices in " << iteration << " levels\n";
  std::cout << (mismatches == 0 ? "matches the built-in BFS" : "MISMATCH with the built-in BFS") << "\n";
  return mismatches == 0 ? 0 : 1;
}
```

Output on the default 64 × 64 grid:

```
level 0: 1 vertices, 2 edges
level 1: 2 vertices, 6 edges
level 2: 3 vertices, 10 edges
...
level 126: 1 vertices, 2 edges
reached 4096 of 4096 vertices in 127 levels
matches the built-in BFS
```

The same structure fits most frontier algorithms:

1. allocate per-vertex state in USM, and two frontiers;
2. seed the input frontier;
3. loop while the input frontier is not empty: run operators that read `in` and write `out`, then
   `swap(in, out)` and `out.clear()`;
4. copy the state back to the host.

The functor decides what an edge does. Change it and the same loop computes something else: SSSP (relax with an
atomic minimum), reachability (no levels, only a visited flag), or label propagation (atomic maximum of labels).

## 4. Multi-source k-hop neighbourhood {#ex_khop}

This example finds every vertex within `k` hops of a set of seed vertices. It shows how to seed a frontier with many
vertices from a kernel, rather than with one host-side `insert()` per vertex, and how to accumulate frontiers with
`merge`.

```cpp
#include <iostream>
#include <vector>

#include <sycl/sycl.hpp>
#include <sygraph/sygraph.hpp>

using vertex_t = unsigned int;
using weight_t = float;

int main() {
  namespace ops = sygraph::operators;
  using sygraph::frontier::frontier_type;
  using sygraph::frontier::frontier_view;

  // A directed ring 0 -> 1 -> ... -> n-1 -> 0.
  const vertex_t n = 1000;
  std::vector<vertex_t> src(n), dst(n);
  for (vertex_t v = 0; v < n; ++v) {
    src[v] = v;
    dst[v] = (v + 1) % n;
  }
  sygraph::formats::COO<weight_t, vertex_t, vertex_t> coo{src, dst, std::vector<weight_t>(n, 1.0f)};
  auto csr = sygraph::io::csr::fromCOO(coo);

  sycl::queue q{sycl::gpu_selector_v};
  auto G = sygraph::graph::build::fromCSR<sygraph::memory::space::device>(q, csr, {.directed = true, .weighted = false});

  // Seeds: every 100th vertex. They are copied to the device and inserted from one kernel.
  std::vector<vertex_t> seeds;
  for (vertex_t v = 0; v < n; v += 100) { seeds.push_back(v); }
  vertex_t* seeds_dev = sycl::malloc_device<vertex_t>(seeds.size(), q);
  q.copy(seeds.data(), seeds_dev, seeds.size()).wait();

  auto in = sygraph::frontier::makeFrontier<frontier_view::vertex, frontier_type::mlb>(q, G);
  auto out = sygraph::frontier::makeFrontier<frontier_view::vertex, frontier_type::mlb>(q, G);
  auto reached = sygraph::frontier::makeFrontier<frontier_view::vertex, frontier_type::mlb>(q, G);

  auto in_dev = in.getDeviceFrontier();
  q.parallel_for(sycl::range<1>{seeds.size()}, [=](sycl::id<1> i) { in_dev.insert(seeds_dev[i]); }).wait();
  reached.merge(in);

  // visited[v] == 1 once v has been reached, so no vertex enters a frontier twice.
  int* visited = sycl::malloc_device<int>(n, q);
  q.fill(visited, 0, n).wait();
  q.parallel_for(sycl::range<1>{seeds.size()}, [=](sycl::id<1> i) { visited[seeds_dev[i]] = 1; }).wait();

  const int k = 3;
  for (int hop = 0; hop < k && !in.empty(); ++hop) {
    ops::advance::frontier<ops::load_balancer::workgroup_mapped, frontier_view::vertex, frontier_view::vertex>(
        G, in, out, [=](auto u, auto v, auto edge, auto weight) -> bool {
          int expected = 0;
          return sygraph::sync::cas(visited + v, expected, 1);
        })
        .waitAndThrow();
    reached.merge(out);
    sygraph::frontier::swap(in, out);
    out.clear();
  }

  // 10 seeds, each reaching itself and its 3 successors on the ring.
  std::cout << "vertices within " << k << " hops of the seeds: " << reached.size() << "\n";  // prints 40

  sycl::free(visited, q);
  sycl::free(seeds_dev, q);
  return 0;
}
```

The `reached` frontier works as a set: `merge` adds each level to it, and `size()` counts its members.

## 5. Neighbour aggregation with pull {#ex_aggregate}

This example computes, for every vertex, the mean of a feature over its **in**-neighbours, as in one layer of a
graph neural network. It runs a `pull_all` advance over the whole graph (`frontier_view::graph`, so no frontier is
needed), and uses the inverse graph for in-degrees.

```cpp
#include <iostream>
#include <vector>

#include <sycl/sycl.hpp>
#include <sygraph/sygraph.hpp>

using vertex_t = unsigned int;
using weight_t = float;

int main() {
  namespace ops = sygraph::operators;
  using sygraph::frontier::frontier_type;
  using sygraph::frontier::frontier_view;

  // A small directed graph: 0 -> 2, 1 -> 2, 3 -> 2, 2 -> 3.
  sygraph::formats::COO<weight_t, vertex_t, vertex_t> coo{{0, 1, 3, 2}, {2, 2, 2, 3}, {1, 1, 1, 1}};
  auto csr = sygraph::io::csr::fromCOO(coo);

  sycl::queue q{sycl::gpu_selector_v};
  // directed = true builds the inverse CSR that the pull advance traverses.
  auto G = sygraph::graph::build::fromCSR<sygraph::memory::space::device>(q, csr, {.directed = true, .weighted = false});
  const size_t n = G.getVertexCount();

  // Input feature x and output y, in shared memory so the host can read them directly.
  float* x = sycl::malloc_shared<float>(n, q);
  float* y = sycl::malloc_shared<float>(n, q);
  for (size_t v = 0; v < n; ++v) {
    x[v] = 10.0f * static_cast<float>(v);  // x = {0, 10, 20, 30}
    y[v] = 0.0f;
  }

  // y[v] = sum of x[u] over the in-neighbours u of v.
  // With pull, the functor receives (vertex being computed, one of its in-neighbours, edge, weight).
  // frontier_view::graph processes every vertex, so the frontiers are unused placeholders.
  sygraph::frontier::Frontier<vertex_t, frontier_type::none> no_frontier;
  ops::advance::frontier<ops::direction::pull_all, ops::load_balancer::workgroup_mapped, frontier_view::graph, frontier_view::none>(
      G, no_frontier, no_frontier, [=](auto v, auto u, auto edge, auto weight) {
        sygraph::sync::atomicFetchAdd(y + v, x[u]);
        return false;
      })
      .waitAndThrow();

  // Divide by the in-degree, read from the inverse graph.
  auto inverse = G.getInverseDeviceGraph();
  q.parallel_for(sycl::range<1>{n}, [=](sycl::id<1> v) {
     auto in_degree = inverse.getDegree(v);
     if (in_degree > 0) { y[v] /= static_cast<float>(in_degree); }
   }).wait();

  for (size_t v = 0; v < n; ++v) { std::cout << "y[" << v << "] = " << y[v] << "\n"; }
  // y[0] = 0, y[1] = 0, y[2] = (0 + 10 + 30) / 3 = 13.3333, y[3] = 20

  sycl::free(x, q);
  sycl::free(y, q);
  return 0;
}
```

With a pull advance, the functor's first argument is the vertex being computed and the second one is its
in-neighbour. The graph is built with `directed = true`, so the pull traverses the transposed CSR. One vertex's edges
can be split across work-items, so the accumulation uses an atomic add.

## 6. Approximate betweenness centrality {#ex_bc}

`BC` computes the contribution of one source. Summing it over a random sample of sources gives the usual
approximation of betweenness centrality.

```cpp
#include <algorithm>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#include <sycl/sycl.hpp>
#include <sygraph/sygraph.hpp>

using vertex_t = unsigned int;
using weight_t = float;

int main() {
  // A "barbell": two triangles {0, 1, 2} and {4, 5, 6} joined through vertex 3.
  std::vector<std::pair<vertex_t, vertex_t>> edges = {{0, 1}, {1, 2}, {0, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 6}, {4, 6}};
  std::vector<vertex_t> src, dst;
  for (auto [u, v] : edges) {
    src.insert(src.end(), {u, v});
    dst.insert(dst.end(), {v, u});
  }
  sygraph::formats::COO<weight_t, vertex_t, vertex_t> coo{src, dst, std::vector<weight_t>(src.size(), 1.0f)};
  auto csr = sygraph::io::csr::fromCOO(coo);

  sycl::queue q{sycl::gpu_selector_v};
  auto G = sygraph::graph::build::fromCSR<sygraph::memory::space::device>(q, csr, {.directed = false, .weighted = false});
  const size_t n = G.getVertexCount();

  // Sample the sources (here all of them, since the graph is tiny).
  std::vector<vertex_t> sources(n);
  std::iota(sources.begin(), sources.end(), 0);
  std::shuffle(sources.begin(), sources.end(), std::mt19937{42});
  const size_t samples = std::min<size_t>(n, 64);

  sygraph::algorithms::BC bc{G};
  std::vector<double> centrality(n, 0.0);
  for (size_t i = 0; i < samples; ++i) {
    bc.init(sources[i]);
    bc.run();
    auto delta = bc.getCentrality();
    for (size_t v = 0; v < n; ++v) { centrality[v] += delta[v]; }
  }

  // Scale the sample to the whole graph; halve it because every undirected path is counted from both ends.
  const double scale = static_cast<double>(n) / static_cast<double>(samples) / 2.0;
  for (size_t v = 0; v < n; ++v) { std::cout << "vertex " << v << ": " << centrality[v] * scale << "\n"; }
  // The bridge vertices score highest: 2 and 4 get 8, 3 gets 9, the others 0.
  return 0;
}
```

## 7. The bundled command-line examples {#ex_cli}

Configuring with `-DSYGRAPH_BUILD_EXAMPLES=ON` builds one executable per algorithm into `build/bin`. They read
graphs from files, and are the quickest way to benchmark SYgraph on your own data.

| Executable | Algorithm | Extra options |
|------------|-----------|---------------|
| `bfs` | Breadth-first search | `--advance push\|pull\|hybrid`, `--alpha`, `--beta` |
| `sssp` | Single-source shortest paths | `--algorithm bellman-ford\|delta-stepping` (default `bellman-ford`), `--delta` (bucket width of delta-stepping, default 32) |
| `cc` | Connected components | |
| `bc` | Betweenness centrality (one source) | |
| `tc` | Triangle counting | |
| `pr` | PageRank | `--advance push\|pull\|hybrid\|probe`, `--damping`, `--epsilon`, `--max-iter`, `--top-k`, `--weighted` |
| `kcore` | K-core decomposition | `--advance push\|pull` |

All of them share these options:

| Option | Meaning |
|--------|---------|
| `graph` (positional) | Path to the input graph |
| `-m`, `--matrix-market` | Input is a Matrix Market file |
| `-b`, `--binary` | Input is a SYgraph binary CSR |
| *(neither)* | Input is a COO edge list (see @ref io) |
| `-u`, `--undirected` | Store every COO edge in both directions |
| `-s`, `--source` | Source vertex. Random if omitted. |
| `-c`, `--validate` | Check the result against a CPU implementation |
| `-p`, `--print` | Print the per-vertex result |
| `-v`, `-V` | Print a kernel timing summary or a per-kernel breakdown (needs `SYGRAPH_ENABLE_PROFILING=ON`) |

```bash
# Direction-optimising BFS from vertex 0, validated on the CPU
./build/bin/bfs -m datasets/hollywood-2009/hollywood-2009.mtx -s 0 --advance hybrid -c

# PageRank with the top 20 vertices, reading a binary graph
./build/bin/pr -b graph.bin --top-k 20
```

### Datasets

The `datasets` submodule contains `manager.py`, a script that downloads datasets, converts them to the binary CSR
format and shows information about them:

```bash
cd datasets
python manager.py --help
```

The source of each command-line example is in `examples/<name>/` and is another reference for how to use the library.
The validation functions in those files show how to read the graph's CSR arrays back on the host.
