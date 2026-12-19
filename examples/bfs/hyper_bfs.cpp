/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "../include/utils.hpp"
#include <CLI/CLI.hpp>
#include <sycl/sycl.hpp>
#include <sygraph/sygraph.hpp>

/**
 * Checks the device levels against a host BFS on the incidence matrix.
 *
 * Each level is two hops: the vertices at level k reach their hyperedges (level k), whose unvisited vertices get
 * level k + 1. Both vertex and hyperedge levels are compared.
 */
template<typename HypergraphT, typename BfsT>
bool validate(const HypergraphT& H, BfsT& bfs, uint source) {
  using level_t = uint32_t;
  constexpr level_t unreached = BfsT::unreached();
  const auto& v2e = H.getIncidence();           // rows are vertices
  const auto& e2v = H.getTransposedIncidence(); // rows are hyperedges
  const auto& v_offsets = v2e.getRowOffsets();
  const auto& v_pins = v2e.getColumnIndices();
  const auto& e_offsets = e2v.getRowOffsets();
  const auto& e_pins = e2v.getColumnIndices();
  const size_t n = H.getVertexCount();
  const size_t m = H.getHyperedgeCount();

  std::vector<level_t> vlevel(n, unreached);
  std::vector<level_t> elevel(m, unreached);
  std::vector<uint> frontier{source};
  std::vector<uint> next;
  vlevel[source] = 0;
  for (level_t level = 0; !frontier.empty(); ++level) {
    for (auto v : frontier) {
      for (auto p = v_offsets[v]; p < v_offsets[v + 1]; ++p) {
        auto e = v_pins[p];
        if (elevel[e] != unreached) { continue; }
        elevel[e] = level;
        for (size_t q = e_offsets[e]; q < e_offsets[e + 1]; ++q) {
          auto u = e_pins[q];
          if (vlevel[u] == unreached) {
            vlevel[u] = level + 1;
            next.push_back(u);
          }
        }
      }
    }
    std::swap(frontier, next);
    next.clear();
  }

  auto device_vlevel = bfs.getVertexLevels();
  auto device_elevel = bfs.getHyperedgeLevels();
  size_t v_mismatches = 0;
  size_t e_mismatches = 0;
  for (size_t v = 0; v < n; ++v) { v_mismatches += vlevel[v] != device_vlevel[v]; }
  for (size_t e = 0; e < m; ++e) { e_mismatches += elevel[e] != device_elevel[e]; }
  if (v_mismatches || e_mismatches) { std::cerr << "Mismatches: " << v_mismatches << " vertices, " << e_mismatches << " hyperedges" << std::endl; }
  return v_mismatches == 0 && e_mismatches == 0;
}

int main(int argc, char** argv) {
  std::string path;
  uint source = 0;
  std::string direction = "push";
  float alpha = 7.5f;
  float beta = 24.0f;
  bool check = false;
  size_t repeat = 1;
  IncidenceOptions input;
  RuntimeOptions runtime;
  CLI::App app{"SYgraph hypergraph BFS example"};
  app.add_option("hypergraph", path, "Input file: COO pin list by default; -m, -b, --hgr or the extension pick another format")->required();
  configureIncidenceCLI(app, input);
  configureRuntimeCLI(app, runtime);
  app.add_option("-s,--source", source, "Source vertex");
  app.add_option("--advance", direction, "Advance direction (push|pull|hybrid)")->check(CLI::IsMember({"push", "pull", "hybrid"}));
  app.add_option("--alpha", alpha, "Hybrid only: a side starts pulling when the frontier's edges exceed its unexplored edges / alpha")
      ->check(CLI::PositiveNumber);
  app.add_option("--beta", beta, "Hybrid only: a side goes back to pushing when the frontier holds fewer than side / beta elements")
      ->check(CLI::PositiveNumber);
  app.add_flag("-c,--validate", check, "Validate algorithm output against CPU implementation");
  app.add_option("-r,--repeat", repeat, "Run the search this many times and report the median host time")->check(CLI::PositiveNumber);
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
  std::cerr << "[*] " << H.getVertexCount() << " vertices, " << H.getHyperedgeCount() << " hyperedges, " << H.getPinCount() << " pins"
            << std::endl;

  sygraph::algorithms::HypergraphBFS bfs{H};
  bfs.init(source);
  using bfs_direction = sygraph::algorithms::bfs_direction;
  auto d = direction == "pull" ? bfs_direction::pull : direction == "hybrid" ? bfs_direction::hybrid : bfs_direction::push;
  HostTimer timer;
  size_t levels = 0;
  std::vector<double> times;
  for (size_t r = 0; r < repeat; ++r) {
    if (r > 0) {
      bfs.init(source);
      clearProfilingOutput();
    }
    timer.start(q);
    levels = bfs.run(d, alpha, beta);
    timer.stop(q);
    times.push_back(timer.milliseconds());
  }
  if (repeat > 1) {
    std::sort(times.begin(), times.end());
    std::cout << "Median Host Time: " << std::fixed << std::setprecision(3) << times[times.size() / 2] << " ms (min " << times.front() << ", max "
              << times.back() << ", runs " << repeat << ")" << std::endl;
  }

  auto vlevels = bfs.getVertexLevels();
  size_t reached = 0;
  for (auto l : vlevels) { reached += l != decltype(bfs)::unreached(); }
  std::cout << "Levels: " << levels << ", reached vertices: " << reached << "/" << vlevels.size() << ", pull hops: " << bfs.getPullHopCount()
            << std::endl;

  bool ok = true;
  if (check) {
    auto validation_start = std::chrono::high_resolution_clock::now();
    ok = validate(H, bfs, source);
    auto validation_end = std::chrono::high_resolution_clock::now();
    std::cout << "Validation: [" << (ok ? successString() : failString())
              << "] | Validation Time: " << std::chrono::duration_cast<std::chrono::milliseconds>(validation_end - validation_start).count() << " ms"
              << std::endl;
  }

  printProfilingOutput(runtime);
  // Profiling events must be released before queue/runtime teardown at exit.
  clearProfilingOutput();
  timer.print();
  return ok ? 0 : 1;
}
