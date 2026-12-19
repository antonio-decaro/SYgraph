// Ligra (github.com/jshun/ligra, apps/BFS.C: edgeMap with its push/pull switch, OpenMP) on a hypergraph through a
// graph: s = 1, BFS from a vertex on the star expansion; s >= 2, s-BFS from a hyperedge on the s-line graph
// (host_graph.hpp). Conversion: building that graph plus Ligra's vertex array (the neighbour lists are ours, shared
// without a copy). Compute: the BFS of apps/BFS.C, median of -r runs. Prints the reached nodes; -c checks them.
// Build: g++ -O3 -std=c++17 -fopenmp -DOPENMP -DLONG -I$LIGRA/ligra ligra_bfs.C -o ligra_bfs
#include "host_graph.hpp"

#include "parallel.h"
#undef parallel_main
#define parallel_main ligra_unused_main
#include "ligra.h"

#include <algorithm>

template<class vertex>
void Compute(graph<vertex>&, commandLine) {}

struct BFS_F {
  uintE* Parents;
  BFS_F(uintE* _Parents) : Parents(_Parents) {}
  inline bool update(uintE s, uintE d) {
    if (Parents[d] == UINT_E_MAX) {
      Parents[d] = s;
      return 1;
    }
    return 0;
  }
  inline bool updateAtomic(uintE s, uintE d) { return (CAS(&Parents[d], UINT_E_MAX, s)); }
  inline bool cond(uintE d) { return (Parents[d] == UINT_E_MAX); }
};

struct NoDelete : Deletable {
  void del() override {}
};

int main(int argc, char** argv) {
  DriverArgs a = parseDriverArgs(argc, argv);
  HostCsr g;
  double conv = 0;
  uint64_t src = 0;
  if (!buildStrategyGraph(a, g, conv, src)) { return 3; }
  auto t0 = std::chrono::steady_clock::now();
  const long n = static_cast<long>(g.rows);
  symmetricVertex* V = newA(symmetricVertex, n);
  parallel_for(long i = 0; i < n; i++) {
    V[i].setOutNeighbors(reinterpret_cast<uintE*>(g.col.data() + g.off[i]));
    V[i].setOutDegree(static_cast<uintT>(g.off[i + 1] - g.off[i]));
  }
  graph<symmetricVertex> G(V, n, static_cast<long>(g.edges()), new NoDelete());
  conv += msSince(t0);
  std::vector<double> times;
  long reached = 0;
  uintE* Parents = newA(uintE, n);
  for (int r = 0; r < a.runs; ++r) {
    auto t1 = std::chrono::steady_clock::now();
    parallel_for(long i = 0; i < n; i++) Parents[i] = UINT_E_MAX;
    Parents[src] = src;
    vertexSubset Frontier(n, static_cast<uintE>(src));
    while (!Frontier.isEmpty()) {
      vertexSubset output = edgeMap(G, Frontier, BFS_F(Parents));
      Frontier.del();
      Frontier = output;
    }
    Frontier.del();
    times.push_back(msSince(t1));
    reached = std::count_if(Parents, Parents + n, [](uintE p) { return p != UINT_E_MAX; });
  }
  std::sort(times.begin(), times.end());
  std::printf("Reached: %ld\n", reached);
  if (a.check) { std::printf("Validation: [%s]\n", static_cast<uint64_t>(reached) == hostReached(g, src) ? "OK" : "FAILED"); }
  std::printf("Conversion Time: %.3f ms\nCompute Time: %.3f ms\n", conv, times[times.size() / 2]);
  return 0;
}
