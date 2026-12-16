SYgraph is a high-performance graph analytics framework built using [SYCL](https://www.khronos.org/sycl/) and C++20. It is designed for heterogeneous systems, allowing for optimized graph processing across various GPU backends, including support for Intel, AMD, and NVIDIA devices. By leveraging SYCL's abstraction, SYgraph aims to maximize hardware resource utilization, specifically optimizing for sparse dataset processing.

## At a glance

```cpp
#include <sygraph/sygraph.hpp>

// Read a graph, upload it to the GPU, run BFS.
sygraph::graph::Properties props;
auto csr = sygraph::io::csr::fromMM<float, unsigned, unsigned>("graph.mtx", &props);

sycl::queue q{sycl::gpu_selector_v};
auto G = sygraph::graph::build::fromCSR<sygraph::memory::space::device>(q, csr, props);

sygraph::algorithms::BFS bfs{G};
bfs.init(/*source=*/0);
bfs.run(sygraph::algorithms::bfs_direction::hybrid);
auto distances = bfs.getDistances();
```

Or write your own algorithm with the frontier operators:

```cpp
while (!in.empty()) {
  sygraph::operators::advance::frontier<load_balancer::workgroup_mapped, frontier_view::vertex, frontier_view::vertex>(
      G, in, out, [=](auto src, auto dst, auto edge, auto weight) -> bool {
        vertex_t expected = unvisited;
        return sygraph::sync::cas(level + dst, expected, iter + 1);   // claim dst for the next level
      }).waitAndThrow();
  sygraph::frontier::swap(in, out);
  out.clear();
  ++iter;
}
```

## Features

- **Cross-platform support**: built on SYCL, SYgraph runs on Intel, AMD and NVIDIA GPUs.
- **Header-only**: include `<sygraph/sygraph.hpp>` and link the `sygraph` CMake target.
- **Core primitives**:
  - `Advance`: traverses the edges of a frontier, in push or pull direction, with several load-balancing strategies.
  - `Filter`: selects vertices of a frontier with a predicate, or splits them between two frontiers.
  - `Compute`: applies a function, or a reduction, over the vertices of a frontier.
  - `Intersection`: intersects frontiers; adjacency-list intersection supports triangle counting.
- **Kernel fusion**: user lambdas are compiled into the primitives' kernels, so traversal and per-edge work run in one launch.
- **Optimized frontiers**: a multi-level bitmap frontier keeps sparse iterations cheap and balances work across sub-groups.
- **Built-in algorithms**: BFS (push, pull, direction-optimising), SSSP (Bellman-Ford and delta-stepping), connected components, betweenness centrality, triangle counting, PageRank and k-core decomposition.

## Documentation

Start with **Getting Started**, then read **Core Concepts**. **Examples** has complete programs you can copy.

- \subpage getting_started — requirements, adding SYgraph to a project, a first program.
- \subpage core_concepts — graphs, memory spaces, frontiers, operators and how they fit together.
- \subpage examples_page — complete programs, from running algorithms to writing new ones.
- \subpage io — reading Matrix Market, edge-list and binary graphs, or building graphs in code.
- \subpage frontiers — frontier implementations and their host and device APIs.
- \subpage operators — advance, filter, compute and intersection in detail.
- \subpage algorithms — the built-in algorithms and their parameters.
- \subpage configuration — build options, device tuning and profiling.
- \subpage performance — SYgraph compared with Gunrock and cuGraph on an NVIDIA GPU.

The **API reference** (Namespaces, Classes and Files in the navigation) is generated from the source code comments.

## Contributing

We welcome contributions! If you have improvements or bug fixes, please fork the repository and open a pull request
against the `develop` branch. Ensure your changes are tested on multiple backends where possible.

## License

This project is licensed under the Apache License 2.0. See the
[LICENSE](https://github.com/antonio-decaro/SYgraph/blob/main/LICENSE) file for details.
