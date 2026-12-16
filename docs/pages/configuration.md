# Configuration and Profiling {#configuration}

[TOC]

## CMake options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `SYGRAPH_BITMAP_SIZE` | Integer | `32` | Frontier bitmap word size in bits: `32` or `64`. Defines `BITMAP_SIZE`. |
| `SYGRAPH_ENABLE_PROFILING` | Boolean | `OFF` | Records operator kernel events for `sygraph::Profiler`. Defines `ENABLE_PROFILING`. |
| `SYGRAPH_ENABLE_COUNTERS` | Boolean | `OFF` | Counts the work of every work-item in the operator kernels for `sygraph::Counters` (slows them down). Defines `SYGRAPH_ENABLE_COUNTERS`. |
| `SYGRAPH_ENABLE_PREFETCH` | Boolean | `OFF` | Prefetches `shared` USM allocations to the device when they are made. Defines `ENABLE_PREFETCH`. |
| `SYGRAPH_BUILD_EXAMPLES` | Boolean | `OFF` | Builds the command-line examples into `build/bin`. |
| `SYGRAPH_BUILD_TESTS` | Boolean | `OFF` | Builds the test suite; run it with `ctest --test-dir build/tests`. |
| `SYGRAPH_DOCS` | Boolean | `OFF` | Adds the `doc` target, which generates this documentation into `build/docs`. |
| `GRAPH_LOCATION` | String | `device` | Examples only: memory space of the graph, `host`, `device` or `shared`. |
| `ARCH` | String | empty | Examples and tests only: ahead-of-time target passed to `-fsycl-targets`, e.g. `nvidia_gpu_sm_80`, `spir64`, `amd_gpu_gfx90a`. |

The four `SYGRAPH_*` library options become `INTERFACE` compile definitions of the `sygraph` target. Every target
that links `sygraph` gets them. Without CMake, define them yourself (e.g. `-DBITMAP_SIZE=32`).

## Tuning for the device

### `BITMAP_SIZE`

The multi-level bitmap frontier maps one bitmap word to one sub-group (warp or wavefront). Set `SYGRAPH_BITMAP_SIZE`
to the device's sub-group size:

| Device | Typical sub-group size | `SYGRAPH_BITMAP_SIZE` |
|--------|------------------------|-----------------------|
| NVIDIA GPUs | 32 | `32` |
| Intel GPUs | 16 or 32 | `32` |
| AMD GPUs (CDNA, GCN) | 64 | `64` |
| AMD GPUs (RDNA) | 32 (wave32) | `32` |

### Work-group size

The work-group size of the operator and frontier kernels is a runtime setting, 512 by default:

```cpp
#include <sygraph/sygraph.hpp>

sygraph::config::setWorkGroupSize(256); // applies to every kernel launched afterwards
```

The examples expose it as `-w, --wg-size`. The value must not exceed the device's maximum work-group size
(`sycl::info::device::max_work_group_size`) and must be a multiple of its sub-group size. It is checked against the
device the first time a kernel uses it, and `std::invalid_argument` is thrown if it does not fit. The multi-level
bitmap frontier uses `work-group size × BITMAP_SIZE × 4` bytes of local memory per work-group, so large sizes with
64-bit bitmaps may not fit on every device. `512` works well on current GPUs. Try `256` or `1024` when tuning for a
specific device.

### Graph location

The memory space passed to `graph::build::fromCSR<Space>` (see @ref core_concepts) has a large effect on performance.
`device` is the fastest. Use `shared` with `SYGRAPH_ENABLE_PREFETCH=ON` when you need the graph on both sides, and
`host` only for debugging.

### Ahead-of-time compilation

Without a target, the SYCL compiler emits intermediate code that is JIT-compiled the first time each kernel is
launched, which adds latency to the first run. Compile ahead of time for the target device with `-DARCH=<target>`
(examples and tests) or `-fsycl-targets=<target>` (your own project).

## Profiling

Build with `-DSYGRAPH_ENABLE_PROFILING=ON`. The operators and algorithms then record the event of every kernel they
launch, grouped by tag (`advance`, `filter`, `computeActiveFrontier`, …), and `sygraph::Profiler` reports the
times. The queue must be created with profiling enabled:

```cpp
#include <sygraph/sygraph.hpp>

sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::enable_profiling()};
auto G = sygraph::graph::build::fromCSR<sygraph::memory::space::device>(q, csr, props);

sygraph::algorithms::BFS bfs{G};
bfs.init(0);
bfs.run();

sygraph::Profiler::print();       // time per tag, total GPU time and edge throughput (MTEPS)
sygraph::Profiler::print(true);   // same, with the time of every launch
sygraph::Profiler::clear();       // release the recorded events
```

Output of a BFS on a graph with 200,000 vertices and 4 million edges, on an A100:

```
 Kernel [clearFrontierLevel_1 x 4] Time: 0.01741 ms
 Kernel [clearFrontierLevel_0 x 4] Time: 0.024576 ms
 Kernel [advance x 4] Time: 0.698368 ms
 Kernel [frontier_size_fetch x 4] Time: 0.062465 ms
 Kernel [computeActiveFrontier x 4] Time: 0.065535 ms
 Kernel [clearFrontierOffsets x 4] Time: 0.016385 ms
 Kernel [isFrontierEmpty x 5] Time: 0.036864 ms
 Kernel [insertFrontierElement x 1] Time: 0.012289 ms
Total GPU Time: 0.933892 ms
Total Edge-Througput (MTEPS): 4283.15 MTEPS
```

The edge throughput counts the edges the algorithm reports as visited, through `Profiler::addVisitedEdges`.

@note Call `sygraph::Profiler::clear()` before your program exits. The recorded events must be released while the
SYCL runtime is still alive.

Without the option, `sygraph::Profiler` is still defined but every member does nothing, so code that calls it needs
no `#ifdef`. To time your own kernels or operators, record their events as well:

```cpp
auto e = sygraph::operators::advance::frontier<...>(G, in, out, functor);
sygraph::Profiler::addEvent(e, "my_advance");          // compiles to nothing without the option
sygraph::Profiler::addEvent(e, "my_level_", level);    // tag "my_level_<level>", built only when profiling

if constexpr (sygraph::profiling_enabled) {            // skip work done only to feed the profiler
  sygraph::Profiler::addVisitedEdges(countVisitedEdges());
}
```

You can also read the time of a single operator directly from its event, when the queue has profiling enabled,
without the `ENABLE_PROFILING` macro:

```cpp
sygraph::Event e = sygraph::operators::advance::frontier<...>(G, in, out, functor);
e.waitAndThrow();
float ms = e.getRuntime();
```

## Work counters

Build with `-DSYGRAPH_ENABLE_COUNTERS=ON` to see how the work of an operator is spread over the device. Every advance
load balancer (`workgroup_mapped`, `subgroup_mapped`, `workitem_mapped`, `bucketing`), the three filters (`external`,
`split`, `inplace`) and both compute operators (`execute`, `reduce`) then count, for every work-item:

| Counter | What it counts |
|---------|----------------|
| `vertices` | Advances: input vertices whose edges were expanded, on the work-item that owns the vertex. Filters and compute: frontier elements the functor was called on. |
| `edges` | Edges the work-item visited (advances only). |
| `inserts` | Elements inserted into the output frontier: an advance's accepted edges, the elements an `external` or `split` filter writes. |
| `global_atomics` | Estimated device atomics of the inserts and removals: none when the bit is already set (MLB, sparse), one fetch-or on the bitmap word, one more when a sparse frontier lists the element, one fetch-and per removal. |
| `removes` | Elements an in-place filter removed. |

`sygraph::Counters` keeps one summary per launch: totals, one value per work-group, quantiles per sub-group and
work-item, and the full rows of the busiest and a median work-group. Without the option every counting call compiles
to nothing, and the `sygraph::Counters` functions do nothing, so code that calls them needs no `#ifdef`.

The algorithms name each launch with its step and iteration (`push`/`pull` per BFS level, `advance` and `filter` per
Bellman-Ford SSSP iteration, `advance` and `split` in delta-stepping SSSP, `forward`/`backward` per BC depth, `compute` and `push` per k-core round, and so on).
The intersection operator has no kernel of its own (it calls the frontier set operations), so it is not counted. In your own code, call `label()` right after the
launch; an unlabelled launch keeps its operator's name:

```cpp
auto e = sygraph::operators::advance::frontier<...>(G, in, out, functor);
sygraph::Counters::label("my_advance", iter);
...
sygraph::Counters::writeJson("counters.json"); // or read Counters::snapshots()
sygraph::Counters::clear();                    // before the queue is destroyed
```

The counters of a launch are read back when the next instrumented launch starts, or by `writeJson()`, `snapshots()`
and `flush()`. Reading them waits for the kernel, so a counted run is serialised and its timings are not
representative. Every example takes `--counters <file>` when built with the option.

## Building this documentation

```bash
cmake -S . -B build -DSYGRAPH_DOCS=ON
cmake --build build --target doc
# open build/docs/index.html
```

If Doxygen is not installed, the build downloads a pinned Doxygen release on Linux x86-64 hosts. The pages are
written in Markdown under `docs/pages/`, and the API reference is generated from the comments in `include/`.
