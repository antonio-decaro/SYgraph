// Host-side graphs built from a hypergraph, shared by the drivers of the graph frameworks (GAPBS, Ligra, Gunrock,
// cuGraph's input writer): the star expansion (s = 1) and the s-line graph (s >= 2), as a symmetric CSR with 64-bit
// offsets. Both are built from the incidence in memory with OpenMP, so their time is the conversion a graph framework
// needs before it can run BFS on a hypergraph.
//
//   star expansion: n + m nodes, vertex v is node v, hyperedge e is node n + e, one edge per pin, both directions.
//   s-line graph:   m nodes, f - e when |f ∩ e| >= s (f != e), both directions. Two passes over the hyperedges with a
//                   dense counter and a touched list per thread (the CPU baseline of ../../s_overlap/cpu_sline.cpp):
//                   count the row lengths, then fill. The count pass gives the size: above `max_bytes` the graph is
//                   not built and SLineTooLarge carries the directed edge count.
//   clique expansion (--clique, s = 1): n nodes, u - v when they share a hyperedge: the 1-line graph of the dual
//                   hypergraph (vertices and hyperedges swapped), built by the same two passes.
#pragma once

#include "../../s_overlap/hgr.hpp"

#include <omp.h>

#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

struct HostCsr {
  uint64_t rows = 0;
  std::vector<uint64_t> off; // rows + 1
  std::vector<uint32_t> col;
  uint64_t edges() const { return off.empty() ? 0 : off.back(); }
};

struct SLineTooLarge : std::runtime_error {
  uint64_t directed_edges;
  explicit SLineTooLarge(uint64_t e) : std::runtime_error("s-line graph too large"), directed_edges(e) {}
};

inline double msSince(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

inline HostCsr starExpansion(const Incidence& h) {
  HostCsr g;
  const uint64_t n = h.n, m = h.m;
  g.rows = n + m;
  g.off.resize(g.rows + 1);
  g.off[0] = 0;
  for (uint64_t v = 0; v < n; ++v) { g.off[v + 1] = h.vptr[v + 1]; }
  const uint64_t pins = h.vptr[n];
  for (uint64_t e = 0; e < m; ++e) { g.off[n + e + 1] = pins + h.eptr[e + 1]; }
  g.col.resize(2 * pins);
#pragma omp parallel for schedule(static)
  for (uint64_t p = 0; p < pins; ++p) { g.col[p] = static_cast<uint32_t>(n + h.vidx[p]); }
#pragma omp parallel for schedule(static)
  for (uint64_t p = 0; p < pins; ++p) { g.col[pins + p] = h.eidx[p]; }
  return g;
}

/// Calls emit(e) for every hyperedge e != f with |f ∩ e| >= s. cnt/mark/touched are the calling thread's scratch.
template<typename Emit>
inline void sNeighbours(const Incidence& h, uint32_t f, uint32_t s, std::vector<uint32_t>& cnt, std::vector<uint32_t>& mark,
                        std::vector<uint32_t>& touched, Emit&& emit) {
  touched.clear();
  for (auto p = h.eptr[f]; p < h.eptr[f + 1]; ++p) {
    const uint32_t v = h.eidx[p];
    for (auto q = h.vptr[v]; q < h.vptr[v + 1]; ++q) {
      const uint32_t e = h.vidx[q];
      if (e == f) { continue; }
      if (mark[e] != f) {
        mark[e] = f;
        cnt[e] = 0;
        touched.push_back(e);
      }
      ++cnt[e];
    }
  }
  for (uint32_t e : touched) {
    if (cnt[e] >= s) { emit(e); }
  }
}

inline HostCsr sLineGraph(const Incidence& h, uint32_t s, uint64_t max_bytes) {
  HostCsr g;
  const uint32_t m = h.m;
  g.rows = m;
  g.off.assign(static_cast<uint64_t>(m) + 1, 0);
#pragma omp parallel
  {
    std::vector<uint32_t> cnt(m), mark(m, UINT32_MAX), touched;
#pragma omp for schedule(dynamic, 256)
    for (uint32_t f = 0; f < m; ++f) {
      uint64_t d = 0;
      sNeighbours(h, f, s, cnt, mark, touched, [&](uint32_t) { ++d; });
      g.off[f + 1] = d;
    }
  }
  for (uint64_t f = 0; f < m; ++f) { g.off[f + 1] += g.off[f]; }
  const uint64_t e = g.off[m];
  if (8 * (static_cast<uint64_t>(m) + 1) + 4 * e > max_bytes) { throw SLineTooLarge(e); }
  g.col.resize(e);
#pragma omp parallel
  {
    std::vector<uint32_t> cnt(m), mark(m, UINT32_MAX), touched;
#pragma omp for schedule(dynamic, 256)
    for (uint32_t f = 0; f < m; ++f) {
      uint64_t pos = g.off[f];
      sNeighbours(h, f, s, cnt, mark, touched, [&](uint32_t x) { g.col[pos++] = x; });
    }
  }
  return g;
}

/// Host BFS reached count (validation of the drivers on small inputs).
inline uint64_t hostReached(const HostCsr& g, uint64_t source) {
  std::vector<char> seen(g.rows, 0);
  std::vector<uint64_t> q{source};
  seen[source] = 1;
  for (size_t i = 0; i < q.size(); ++i) {
    for (auto p = g.off[q[i]]; p < g.off[q[i] + 1]; ++p) {
      if (!seen[g.col[p]]) {
        seen[g.col[p]] = 1;
        q.push_back(g.col[p]);
      }
    }
  }
  return q.size();
}

/// Common command line of the drivers: <hypergraph> -s s [--source x] [-r runs] [-c] [--max-gb g].
/// s = 1: BFS from vertex `source` on the star expansion; s >= 2: s-BFS from hyperedge `source` on the s-line graph.
struct DriverArgs {
  std::string path;
  uint32_t s = 1;
  uint64_t source = 0;
  int runs = 5;
  bool check = false;
  bool clique = false;
  double max_gb = 150;
};

inline DriverArgs parseDriverArgs(int argc, char** argv) {
  DriverArgs a;
  if (argc < 2) { throw std::runtime_error("usage: <hypergraph> [-s s] [--clique] [--source x] [-r runs] [-c] [--max-gb g]"); }
  a.path = argv[1];
  for (int i = 2; i < argc; ++i) {
    std::string o = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) { throw std::runtime_error("missing value for " + o); }
      return argv[++i];
    };
    if (o == "-s") {
      a.s = std::stoul(val());
    } else if (o == "--source") {
      a.source = std::stoull(val());
    } else if (o == "-r") {
      a.runs = std::stoi(val());
    } else if (o == "--clique") {
      a.clique = true;
    } else if (o == "-c") {
      a.check = true;
    } else if (o == "--max-gb") {
      a.max_gb = std::stod(val());
    } else {
      throw std::runtime_error("unknown option " + o);
    }
  }
  return a;
}

/// Loads the hypergraph and builds the graph the strategy needs; prints the conversion time and the graph size.
/// Returns false (after printing OOM and the projected size) when the s-line graph is over the budget.
inline bool buildStrategyGraph(const DriverArgs& a, HostCsr& g, double& conversion_ms, uint64_t& source_node) {
  const Incidence h = readInput(a.path);
  std::printf("[*] %u vertices, %u hyperedges, %zu pins, s = %u, threads %d\n", h.n, h.m, h.eidx.size(), a.s, omp_get_max_threads());
  Incidence dual; // the hypergraph with vertices and hyperedges swapped (clique expansion), copied before the timer
  if (a.s <= 1 && a.clique) {
    dual.n = h.m;
    dual.m = h.n;
    dual.eptr = h.vptr;
    dual.eidx = h.vidx;
    dual.vptr = h.eptr;
    dual.vidx = h.eidx;
  }
  auto t0 = std::chrono::steady_clock::now();
  if (a.s <= 1 && a.clique) {
    try {
      g = sLineGraph(dual, 1, static_cast<uint64_t>(a.max_gb * (1ull << 30)));
    } catch (const SLineTooLarge& e) {
      std::printf("Projected clique edges: %llu\nOOM: clique expansion over %.0f GB\n", static_cast<unsigned long long>(e.directed_edges / 2), a.max_gb);
      return false;
    }
    source_node = a.source; // vertex v is node v
  } else if (a.s <= 1) {
    g = starExpansion(h);
    source_node = a.source; // vertex v is node v
  } else {
    try {
      g = sLineGraph(h, a.s, static_cast<uint64_t>(a.max_gb * (1ull << 30)));
    } catch (const SLineTooLarge& e) {
      std::printf("Projected s-line edges: %llu\nOOM: s-line graph over %.0f GB\n", static_cast<unsigned long long>(e.directed_edges / 2), a.max_gb);
      return false;
    }
    source_node = a.source; // hyperedge f is node f
  }
  conversion_ms = msSince(t0);
  std::printf("graph: %llu nodes, %llu directed edges, built in %.3f ms\n", static_cast<unsigned long long>(g.rows),
              static_cast<unsigned long long>(g.edges()), conversion_ms);
  return true;
}
