// CPU baseline for the s-overlap operator: the per-hyperedge counting of Liu et al. (IPDPS'22), with a dense counter
// array and a touched list per thread instead of a hash map, parallel over hyperedges with OpenMP.
//   count: s-line edges (pairs f < e with |f ∩ e| >= s)
//   scc:   s-connected components, edges merged into a lock-free union-find as they are found
// Build: g++ -O3 -fopenmp -std=c++20 cpu_sline.cpp -o cpu_sline
// Usage: cpu_sline file.hgr s count|scc [reps]
#include "hgr.hpp"

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s file.hgr s count|scc [reps]\n", argv[0]);
    return 1;
  }
  const Incidence h = readInput(argv[1]);
  const uint32_t s = std::stoul(argv[2]);
  const std::string algo = argv[3];
  const int reps = argc > 4 ? std::stoi(argv[4]) : 3;
  const uint32_t m = h.m;
  std::vector<double> times;
  uint64_t result = 0;
  for (int r = 0; r < reps; ++r) {
    std::vector<std::atomic<uint32_t>> parent(algo == "scc" ? m : 0);
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < parent.size(); ++i) { parent[i].store(i, std::memory_order_relaxed); }
    auto find = [&](uint32_t x) {
      while (true) {
        uint32_t p = parent[x].load(std::memory_order_relaxed);
        if (p == x) { return x; }
        x = p;
      }
    };
    uint64_t edges = 0;
#pragma omp parallel reduction(+ : edges)
    {
      std::vector<uint32_t> count(m, 0);
      std::vector<uint32_t> touched;
#pragma omp for schedule(dynamic, 256)
      for (uint32_t f = 0; f < m; ++f) {
        if (h.eptr[f + 1] - h.eptr[f] < s) { continue; }
        for (auto p = h.eptr[f]; p < h.eptr[f + 1]; ++p) {
          const uint32_t v = h.eidx[p];
          for (auto q = h.vptr[v]; q < h.vptr[v + 1]; ++q) {
            const uint32_t e = h.vidx[q];
            if (e <= f) { continue; }
            if (count[e]++ == 0) { touched.push_back(e); }
          }
        }
        for (auto e : touched) {
          if (count[e] >= s) {
            ++edges;
            if (algo == "scc") {
              uint32_t a = f, b = e;
              while (true) {
                a = find(a);
                b = find(b);
                if (a == b) { break; }
                if (a > b) { std::swap(a, b); }
                uint32_t expected = b;
                if (parent[b].compare_exchange_strong(expected, a)) { break; }
              }
            }
          }
          count[e] = 0;
        }
        touched.clear();
      }
    }
    if (algo == "scc") {
#pragma omp parallel for
      for (uint32_t i = 0; i < m; ++i) { parent[i].store(find(i), std::memory_order_relaxed); }
      std::vector<uint32_t> roots;
      uint64_t comps = 0;
      for (uint32_t i = 0; i < m; ++i) { comps += parent[i].load() == i; }
      result = comps;
    } else {
      result = edges;
    }
    times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(times.begin(), times.end());
  std::printf("%s s=%u threads=%d result=%llu median_ms=%.3f\n",
              algo.c_str(),
              s,
              omp_get_max_threads(),
              static_cast<unsigned long long>(result),
              times[times.size() / 2]);
  return 0;
}
