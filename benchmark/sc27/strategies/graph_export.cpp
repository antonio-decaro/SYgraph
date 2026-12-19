// Writes the graph a strategy needs (star expansion for s = 1, s-line graph for s >= 2, host_graph.hpp) as raw arrays
// <prefix>.off (int32 or int64 offsets, see <prefix>.meta) and <prefix>.col (int32), for the Python driver of cuGraph
// (cugraph_bfs.py), which has no hypergraph input. Prints the host build time as "Conversion Time"; the time to write
// the arrays (to /dev/shm) is not counted.
// Build: g++ -O3 -std=c++17 -fopenmp graph_export.cpp -o graph_export
// Usage: graph_export <hypergraph> <prefix> [-s s] [--max-gb g]
#include "host_graph.hpp"

#include <climits>
#include <cstdio>
#include <fstream>

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <hypergraph> <prefix> [-s s] [--max-gb g]\n", argv[0]);
    return 1;
  }
  const std::string prefix = argv[2];
  std::vector<char*> rest{argv[0], argv[1]};
  for (int i = 3; i < argc; ++i) { rest.push_back(argv[i]); }
  DriverArgs a = parseDriverArgs(static_cast<int>(rest.size()), rest.data());
  HostCsr g;
  double conv = 0;
  uint64_t src = 0;
  if (!buildStrategyGraph(a, g, conv, src)) { return 3; }
  const bool wide = g.edges() > static_cast<uint64_t>(INT32_MAX);
  {
    std::ofstream off(prefix + ".off", std::ios::binary);
    if (wide) {
      off.write(reinterpret_cast<const char*>(g.off.data()), g.off.size() * 8);
    } else {
      std::vector<int32_t> o(g.off.begin(), g.off.end());
      off.write(reinterpret_cast<const char*>(o.data()), o.size() * 4);
    }
    std::ofstream col(prefix + ".col", std::ios::binary);
    col.write(reinterpret_cast<const char*>(g.col.data()), g.col.size() * 4);
    std::ofstream(prefix + ".meta") << g.rows << " " << g.edges() << " " << (wide ? 64 : 32) << "\n";
    if (!off || !col) {
      std::printf("error: cannot write %s.*\n", prefix.c_str());
      return 2;
    }
  }
  std::printf("Conversion Time: %.3f ms\n", conv);
  return 0;
}
