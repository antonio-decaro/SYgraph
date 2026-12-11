# Getting Started {#getting_started}

[TOC]

This page takes you from a fresh clone to a first program that runs a graph algorithm on a GPU.

## Requirements

| Requirement | Notes |
|-------------|-------|
| C++20 compiler with SYCL 2020 support | [oneAPI DPC++ / icpx](https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler.html) or [AdaptiveCpp](https://adaptivecpp.github.io). The library is tested with icpx. |
| A SYCL device | Intel, AMD and NVIDIA GPUs are supported through the matching SYCL backend (Level Zero/OpenCL, HIP, CUDA). |
| CMake ≥ 3.18 | Only for building the examples, the tests or the documentation, or for installing the package. |
| Doxygen ≥ 1.9.1 | Optional, only for `SYGRAPH_DOCS=ON`. |

To check which devices your SYCL runtime sees, run `sycl-ls` (oneAPI) or `acpp-info` (AdaptiveCpp).

## Getting the source

```bash
git clone --recurse-submodules https://github.com/unisa-hpc/SYgraph.git
cd SYgraph
```

The `datasets` directory is a git submodule holding a dataset manager (see @ref examples_page "Examples"). If you
cloned without `--recurse-submodules`, run `git submodule update --init`.

## Using SYgraph in your project

SYgraph is **header-only**: there is nothing to compile ahead of time. Everything is available through one header:

```cpp
#include <sygraph/sygraph.hpp>
```

The headers read these preprocessor macros, which the CMake target `sygraph` sets for you:

| Macro | Value | Meaning |
|-------|-------|---------|
| `BITMAP_SIZE` | `32` or `64` | Width in bits of a frontier bitmap word. It should match the device's sub-group size (32 on NVIDIA and most Intel GPUs, 64 on many AMD GPUs). |
| `CU_SIZE` | e.g. `512` | Optional. Default work-group size of the kernels (512 if not defined); see `sygraph::config::setWorkGroupSize`. |

See @ref configuration for every build option.

### Option 1: installed CMake package

Install the headers and the CMake package once:

```bash
cmake -S . -B build -DCMAKE_CXX_COMPILER=icpx
cmake --install build --prefix $HOME/.local
```

Then, in your project:

```cmake
cmake_minimum_required(VERSION 3.18)
project(my_graph_app CXX)

set(CMAKE_CXX_STANDARD 20)
find_package(SYgraph REQUIRED)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE sygraph)
# SYCL flags for icpx; adjust -fsycl-targets for your device.
target_compile_options(my_app PRIVATE -fsycl)
target_link_options(my_app PRIVATE -fsycl)
```

Configure with `-DCMAKE_PREFIX_PATH=$HOME/.local` if you installed to a non-default prefix.

### Option 2: add_subdirectory

```cmake
add_subdirectory(external/SYgraph)
target_link_libraries(my_app PRIVATE sygraph)
```

### Option 3: plain compiler invocation

```bash
icpx -fsycl -std=c++20 -O2 \
     -I/path/to/SYgraph/include -DBITMAP_SIZE=32 -DCU_SIZE=512 \
     main.cpp -o my_app
```

To compile ahead of time for one device, add `-fsycl-targets=<target>`, for example
`-fsycl-targets=nvidia_gpu_sm_80` for an A100 or `-fsycl-targets=spir64` for Intel GPUs.

## Your first program

The program below builds a small graph, uploads it to the GPU and runs a breadth-first search.

```cpp
#include <iostream>
#include <sycl/sycl.hpp>
#include <sygraph/sygraph.hpp>

int main() {
  using vertex_t = unsigned int;
  using weight_t = float;

  // 1. Describe the graph on the host, in COO (edge list) form: 0-1, 0-2, 1-3, 2-3, 3-4.
  //    Every undirected edge is stored in both directions.
  std::vector<vertex_t> src = {0, 1, 0, 2, 1, 3, 2, 3, 3, 4};
  std::vector<vertex_t> dst = {1, 0, 2, 0, 3, 1, 3, 2, 4, 3};
  std::vector<weight_t> w(src.size(), 1.0f);
  sygraph::formats::COO<weight_t, vertex_t, vertex_t> coo{src, dst, w};

  // 2. Convert it to CSR, the format the device graph is built from.
  auto csr = sygraph::io::csr::fromCOO(coo);

  // 3. Create a SYCL queue and upload the graph to device memory.
  sycl::queue q{sycl::gpu_selector_v};
  sygraph::graph::Properties props{.directed = false, .weighted = false};
  auto G = sygraph::graph::build::fromCSR<sygraph::memory::space::device>(q, csr, props);

  // 4. Run BFS from vertex 0 and read the result back.
  sygraph::algorithms::BFS bfs{G};
  bfs.init(0);
  bfs.run();

  auto dist = bfs.getDistances();
  for (size_t v = 0; v < dist.size(); ++v) {
    std::cout << "vertex " << v << ": " << dist[v] << " hops\n";
  }
}
```

Every program follows the same four steps:

1. **Read** a graph into a host-side @ref sygraph::formats::CSR "CSR" (directly, or from a
   @ref sygraph::formats::COO "COO" edge list). See @ref io.
2. **Build** a device graph with @ref sygraph::graph::build::fromCSR "graph::build::fromCSR", choosing the memory
   space it lives in. See @ref core_concepts.
3. **Run** a built-in algorithm (@ref algorithms) or your own, composed of operators (@ref operators).
4. **Read back** results with the algorithm's getters, which copy them from the device to the host.

@ref examples_page has longer, complete programs built on the same workflow.

## Building the bundled examples and tests

```bash
cmake -S . -B build \
  -DCMAKE_CXX_COMPILER=icpx \
  -DSYGRAPH_BUILD_EXAMPLES=ON \
  -DSYGRAPH_BUILD_TESTS=ON \
  -DARCH=nvidia_gpu_sm_80        # optional: ahead-of-time target
cmake --build build -j
ctest --test-dir build/tests      # run the test suite
./build/bin/bfs -m graph.mtx       # run an example
```

Example executables are written to `build/bin`. Without `ARCH`, the examples are compiled for every backend that CMake
detects (CUDA, OpenCL, HIP) and JIT-compiled at run time.

## Next steps

- @ref core_concepts explains graphs, memory spaces, frontiers and operators.
- @ref examples_page has complete programs, including one that writes a new algorithm from scratch.
- @ref algorithms documents each built-in algorithm.
