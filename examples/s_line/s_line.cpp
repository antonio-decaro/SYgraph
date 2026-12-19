/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <iostream>
#include <queue>
#include <string>
#include <vector>

#include "../include/utils.hpp"
#include <CLI/CLI.hpp>
#include <sycl/sycl.hpp>
#include <sygraph/sygraph.hpp>

/**
 * s-line graph algorithms on a hypergraph, with the s-overlap operator:
 * - count: number of s-line edges (pairs of hyperedges sharing at least s vertices), one pass;
 * - build: the s-line edge list, two passes (count, then write);
 * - scc:   s-connected components of the hyperedges, one pass with a union-find;
 * - sbfs:  s-walk BFS from a hyperedge, one operator call per level.
 */

namespace {

/// Host reference: for each hyperedge f, its s-neighbours e > f (or all e != f) with their overlaps.
template<typename HypergraphT, typename OnPair>
void hostOverlaps(const HypergraphT& H, uint32_t s, bool upper, OnPair&& on_pair) {
  const auto& v2e = H.getIncidence();
  const auto& e2v = H.getTransposedIncidence();
  const auto& vo = v2e.getRowOffsets();
  const auto& vi = v2e.getColumnIndices();
  const auto& eo = e2v.getRowOffsets();
  const auto& ei = e2v.getColumnIndices();
  const size_t m = H.getHyperedgeCount();
  std::vector<uint32_t> count(m, 0);
  std::vector<uint32_t> touched;
  for (uint32_t f = 0; f < m; ++f) {
    for (auto p = eo[f]; p < eo[f + 1]; ++p) {
      const auto v = ei[p];
      for (auto q = vo[v]; q < vo[v + 1]; ++q) {
        const uint32_t e = vi[q];
        if (e == f || (upper && e < f)) { continue; }
        if (count[e]++ == 0) { touched.push_back(e); }
      }
    }
    for (auto e : touched) {
      if (count[e] >= s) { on_pair(f, e, count[e]); }
      count[e] = 0;
    }
    touched.clear();
  }
}

} // namespace

int main(int argc, char** argv) {
  std::string path;
  std::string algo = "scc";
  uint32_t s = 2;
  uint32_t source = 0;
  bool check = false;
  int reps = 1;
  sygraph::operators::overlap::Config config;
  IncidenceOptions input;
  RuntimeOptions runtime;
  CLI::App app{"SYgraph s-line graph algorithms (s-overlap operator)"};
  app.add_option("hypergraph", path, "Input file: COO pin list by default; -m, -b, --hgr or the extension pick another format")->required();
  configureIncidenceCLI(app, input);
  configureRuntimeCLI(app, runtime);
  app.add_option("-s", s, "Overlap threshold s")->check(CLI::PositiveNumber);
  app.add_option("--algo", algo, "count | build | scc | sbfs")->check(CLI::IsMember({"count", "build", "scc", "sbfs"}));
  app.add_option("--source", source, "sbfs only: source hyperedge (default: the one with the most two-hop work)");
  app.add_option("-r,--reps", reps, "Repetitions; the median time is printed")->check(CLI::PositiveNumber);
  app.add_option("--pool-fraction", config.pool_memory_fraction, "Fraction of the device memory the s-overlap partition pools may take")->check(CLI::Range(0.001f, 0.9f));
  app.add_option("--filter-ratio", config.filter_ratio, "Prefix filtering: smallest work removed, in percent of the work left (0 disables it)");
  app.add_flag("-c,--validate", check, "Validate against a host implementation");
  CLI11_PARSE(app, argc, argv);
  applyRuntimeOptions(runtime);

  sycl::queue q = makeQueue();
  printDeviceInfo(q, "[*] ");
  std::cerr << "[*] Reading " << path << std::endl;
  sygraph::graph::HypergraphProperties properties;
  auto incidence = readIncidence<float, uint, uint>(path, input, &properties);
  sycl::free(sycl::malloc_device<char>(1, q), q); // device context created before the conversion is timed
  q.wait();
  // The host transpose of H (built inside fromIncidence) is excluded from the conversion, as the other strategies'
  // readers build both sides of the incidence before they are timed: it is timed on a copy and subtracted.
  double t_transpose = 0;
  {
    auto t_tr = std::chrono::steady_clock::now();
    auto tr = incidence.pins.invert(incidence.n_hyperedges);
    t_transpose = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tr).count();
  }
  auto t_conv = std::chrono::steady_clock::now();
  auto H = sygraph::graph::build::fromIncidence<sygraph::memory::space::device>(q, std::move(incidence), properties);
  q.wait();
  std::cout << "Host transpose: " << t_transpose << " ms" << std::endl;
  std::cout << "Conversion Time: " << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_conv).count() - t_transpose << " ms" << std::endl;
  const size_t m = H.getHyperedgeCount();
  std::cerr << "[*] " << H.getVertexCount() << " vertices, " << m << " hyperedges, " << H.getPinCount() << " pins, s = " << s << std::endl;

  if (algo == "sbfs" && !app.count("--source")) {
    const auto& vo = H.getIncidence().getRowOffsets();
    const auto& eo = H.getTransposedIncidence().getRowOffsets();
    const auto& ei = H.getTransposedIncidence().getColumnIndices();
    uint64_t best = 0;
    for (uint32_t f = 0; f < m; ++f) {
      uint64_t w = 0;
      for (auto p = eo[f]; p < eo[f + 1]; ++p) { w += vo[ei[p] + 1] - vo[ei[p]] - 1; }
      if (w > best) {
        best = w;
        source = f;
      }
    }
  }

  sygraph::operators::overlap::Workspace ws{q, m, config};
  std::vector<double> times;
  bool ok = true;
  uint64_t result = 0;
  for (int r = 0; r < reps; ++r) {
    const bool last = r == reps - 1;
    auto t0 = std::chrono::steady_clock::now();
    if (algo == "count") {
      result = sygraph::algorithms::countSLineEdges(H, s, ws);
      times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      if (last) {
        std::cout << "s-line edges: " << result << std::endl;
        if (check) {
          uint64_t ref = 0;
          hostOverlaps(H, s, true, [&](uint32_t, uint32_t, uint32_t) { ++ref; });
          ok = ref == result;
        }
      }
    } else if (algo == "build") {
      auto edges = sygraph::algorithms::sLineGraph(H, s, config);
      times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      result = edges.size();
      if (last) {
        std::cout << "s-line edges: " << result << std::endl;
        if (check) {
          std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> ref;
          hostOverlaps(H, s, true, [&](uint32_t f, uint32_t e, uint32_t c) { ref.emplace_back(f, e, c); });
          std::sort(ref.begin(), ref.end());
          std::sort(edges.begin(), edges.end());
          ok = ref == edges;
        }
      }
    } else if (algo == "scc") {
      sygraph::algorithms::HypergraphSCC scc{H, s, config};
      scc.run();
      times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      auto labels = scc.getLabels();
      std::vector<uint32_t> sorted = labels;
      std::sort(sorted.begin(), sorted.end());
      result = std::unique(sorted.begin(), sorted.end()) - sorted.begin();
      if (last) {
        size_t nontrivial = 0, largest = 0;
        uint32_t largest_root = 0, largest_min = 0;
        {
          std::vector<uint32_t> all = labels;
          std::sort(all.begin(), all.end());
          for (size_t i = 0; i < all.size();) {
            size_t j = i;
            while (j < all.size() && all[j] == all[i]) { ++j; }
            nontrivial += j - i > 1;
            if (j - i > largest) {
              largest = j - i;
              largest_root = all[i];
            }
            i = j;
          }
          // The smallest hyperedge id of the largest component (the s-BFS source of the Fig. 3 study).
          largest_min = static_cast<uint32_t>(std::find(labels.begin(), labels.end(), largest_root) - labels.begin());
        }
        std::cout << "s-components: " << result << ", non-trivial: " << nontrivial << std::endl;
        std::cout << "largest s-component: " << largest << " hyperedges, smallest id " << largest_min << std::endl;
        if (check) {
          std::vector<uint32_t> parent(m);
          for (uint32_t i = 0; i < m; ++i) { parent[i] = i; }
          std::function<uint32_t(uint32_t)> find = [&](uint32_t x) {
            while (parent[x] != x) { x = parent[x] = parent[parent[x]]; }
            return x;
          };
          hostOverlaps(H, s, true, [&](uint32_t f, uint32_t e, uint32_t) {
            uint32_t a = find(f), b = find(e);
            if (a != b) { parent[std::max(a, b)] = std::min(a, b); }
          });
          for (uint32_t i = 0; i < m && ok; ++i) { ok = find(i) == labels[i]; }
        }
      }
    } else {
      sygraph::algorithms::HypergraphSBFS sbfs{H, s, config};
      sbfs.init(source);
      auto t1 = std::chrono::steady_clock::now();
      const size_t levels = sbfs.run();
      times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count());
      auto lv = sbfs.getLevels();
      result = std::count_if(lv.begin(), lv.end(), [](auto l) { return l != UINT32_MAX; });
      if (last) {
        std::cout << "source hyperedge: " << source << ", levels: " << levels << ", reached hyperedges: " << result << "/" << m << std::endl;
        if (check) {
          std::vector<std::vector<uint32_t>> adj(m);
          hostOverlaps(H, s, false, [&](uint32_t f, uint32_t e, uint32_t) { adj[f].push_back(e); });
          std::vector<uint32_t> ref(m, UINT32_MAX);
          ref[source] = 0;
          std::queue<uint32_t> fifo;
          fifo.push(source);
          while (!fifo.empty()) {
            auto f = fifo.front();
            fifo.pop();
            for (auto e : adj[f]) {
              if (ref[e] == UINT32_MAX) {
                ref[e] = ref[f] + 1;
                fifo.push(e);
              }
            }
          }
          ok = ref == lv;
        }
      }
    }
  }
  if (check) { std::cout << "Validation: [" << (ok ? successString() : failString()) << "]" << std::endl; }
  std::sort(times.begin(), times.end());
  std::cout << "Median time: " << times[times.size() / 2] << " ms over " << reps << " runs" << std::endl;
  printProfilingOutput(runtime);
  clearProfilingOutput();
  return ok ? 0 : 1;
}
