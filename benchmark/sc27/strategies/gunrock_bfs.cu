// Gunrock (github.com/gunrock/gunrock, "essentials", gunrock::bfs, CUDA) on a hypergraph through a graph: s = 1, BFS
// from a vertex on the star expansion; s >= 2, s-BFS from a hyperedge on the s-line graph. Gunrock has no s-line
// construction, so the graph is built on the host (host_graph.hpp, OpenMP) and uploaded: conversion = host build +
// Gunrock's CSR on the device + graph build. Compute: gunrock::bfs::run, median of -r runs after one untimed run.
// Gunrock's edge type is int: graphs with 2^31 directed edges or more are reported as OOM, as are graphs over the GPU.
// Build: see run_frameworks.sh (nvcc with Gunrock's include paths and flags).
#include "host_graph.hpp"

#include <gunrock/algorithms/bfs.hxx>

#include <algorithm>
#include <climits>

using namespace gunrock;

int main(int argc, char** argv) {
  DriverArgs a = parseDriverArgs(argc, argv);
  a.max_gb = std::min(a.max_gb, 28.0); // the graph must fit the 32 GB device next to its values and the BFS state
  HostCsr g;
  double conv = 0;
  uint64_t src = 0;
  if (!buildStrategyGraph(a, g, conv, src)) { return 3; }
  if (g.edges() >= static_cast<uint64_t>(INT_MAX) || g.rows >= static_cast<uint64_t>(INT_MAX)) {
    std::printf("OOM: %llu directed edges, over Gunrock's 32-bit edge type\n", static_cast<unsigned long long>(g.edges()));
    return 3;
  }
  using vertex_t = int;
  using edge_t = int;
  using weight_t = float;
  cudaFree(nullptr); // device context created before the conversion is timed
  const auto t0 = std::chrono::steady_clock::now();
  format::csr_t<memory_space_t::device, vertex_t, edge_t, weight_t> csr(static_cast<vertex_t>(g.rows), static_cast<vertex_t>(g.rows),
                                                                         static_cast<edge_t>(g.edges()));
  try {
    std::vector<edge_t> off(g.off.begin(), g.off.end());
    thrust::copy(off.begin(), off.end(), csr.row_offsets.begin());
    thrust::copy(reinterpret_cast<const vertex_t*>(g.col.data()), reinterpret_cast<const vertex_t*>(g.col.data()) + g.edges(),
                 csr.column_indices.begin());
    thrust::fill(csr.nonzero_values.begin(), csr.nonzero_values.end(), 1.0f);
  } catch (const std::exception& e) {
    std::printf("OOM: %s\n", e.what());
    return 3;
  }
  graph::graph_properties_t props;
  props.directed = false;
  props.symmetric = true;
  props.weighted = false;
  auto G = graph::build<memory_space_t::device>(props, csr);
  cudaDeviceSynchronize();
  conv += msSince(t0);
  thrust::device_vector<vertex_t> distances(g.rows), predecessors(g.rows);
  auto context = std::make_shared<gcuda::multi_context_t>(0);
  std::vector<double> times;
  vertex_t source = static_cast<vertex_t>(src);
  for (int r = 0; r <= a.runs; ++r) {
    cudaDeviceSynchronize();
    const auto t1 = std::chrono::steady_clock::now();
    gunrock::bfs::run(G, source, distances.data().get(), predecessors.data().get(), context);
    cudaDeviceSynchronize();
    if (r > 0) { times.push_back(msSince(t1)); }
  }
  thrust::host_vector<vertex_t> d = distances;
  const long reached = std::count_if(d.begin(), d.end(), [](vertex_t x) { return x != std::numeric_limits<vertex_t>::max(); });
  std::sort(times.begin(), times.end());
  std::printf("Reached: %ld\n", reached);
  if (a.check) { std::printf("Validation: [%s]\n", static_cast<uint64_t>(reached) == hostReached(g, src) ? "OK" : "FAILED"); }
  std::printf("Conversion Time: %.3f ms\nCompute Time: %.3f ms\n", conv, times[times.size() / 2]);
  return 0;
}
