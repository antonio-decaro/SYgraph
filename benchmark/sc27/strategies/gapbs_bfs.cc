// GAPBS (github.com/sbeamer/gapbs, src/bfs.cc: direction-optimising BFS, OpenMP) on a hypergraph through a graph:
// s = 1, BFS from a vertex on the star expansion; s >= 2, s-BFS from a hyperedge on the s-line graph (host_graph.hpp).
// Conversion: building the star expansion or the s-line graph, plus GAPBS's index array (the neighbour array is ours,
// shared without a copy). Compute: DOBFS, median of -r runs. Prints the reached nodes (vertices + hyperedges on the
// star expansion, hyperedges on the s-line graph); -c checks them against a host BFS.
// Build: g++ -O3 -std=c++17 -fopenmp -I$GAPBS/src gapbs_bfs.cc -o gapbs_bfs
#include "host_graph.hpp"

#define main gapbs_bfs_main
#include "bfs.cc"
#undef main

#include <algorithm>

int main(int argc, char** argv) {
  DriverArgs a = parseDriverArgs(argc, argv);
  HostCsr g;
  double conv = 0;
  uint64_t src = 0;
  if (!buildStrategyGraph(a, g, conv, src)) { return 3; }
  if (g.rows > INT32_MAX) {
    std::printf("OOM: more than 2^31 nodes for GAPBS's 32-bit ids\n");
    return 3;
  }
  auto t0 = std::chrono::steady_clock::now();
  NodeID** index = new NodeID*[g.rows + 1];
  NodeID* neighs = reinterpret_cast<NodeID*>(g.col.data());
#pragma omp parallel for
  for (uint64_t r = 0; r <= g.rows; ++r) { index[r] = neighs + g.off[r]; }
  auto* G = new Graph(static_cast<int64_t>(g.rows), index, neighs); // never destroyed: the neighbours belong to g
  conv += msSince(t0);
  std::vector<double> times;
  int64_t reached = 0;
  for (int r = 0; r < a.runs; ++r) {
    auto t1 = std::chrono::steady_clock::now();
    pvector<NodeID> parent = DOBFS(*G, static_cast<NodeID>(src));
    times.push_back(msSince(t1));
    reached = std::count_if(parent.begin(), parent.end(), [](NodeID p) { return p >= 0; });
  }
  std::sort(times.begin(), times.end());
  std::printf("Reached: %lld\n", static_cast<long long>(reached));
  if (a.check) { std::printf("Validation: [%s]\n", static_cast<uint64_t>(reached) == hostReached(g, src) ? "OK" : "FAILED"); }
  std::printf("Conversion Time: %.3f ms\nCompute Time: %.3f ms\n", conv, times[times.size() / 2]);
  return 0;
}
