/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "../include/utils.hpp"
#include <CLI/CLI.hpp>
#include <sycl/sycl.hpp>
#include <sygraph/algorithms/pr.hpp>
#include <sygraph/sygraph.hpp>

/**
 * Host reference of HypergraphPR (unweighted hyperedges): same formula, same number of iterations. Returns the largest
 * absolute difference from the device ranks.
 */
template<typename HypergraphT>
double validate(const HypergraphT& H, const std::vector<float>& device, float damping, size_t iterations) {
  const auto& v2e = H.getIncidence();
  const auto& e2v = H.getTransposedIncidence();
  const auto& vo = v2e.getRowOffsets();
  const auto& vp = v2e.getColumnIndices();
  const auto& eo = e2v.getRowOffsets();
  const auto& ep = e2v.getColumnIndices();
  const size_t n = H.getVertexCount();
  const size_t m = H.getHyperedgeCount();
  std::vector<double> rank(n, 1.0 / n), next(n), erank(m);
  for (size_t it = 0; it < iterations; ++it) {
    double dangling = 0;
    for (size_t v = 0; v < n; ++v) {
      if (vo[v + 1] == vo[v]) { dangling += rank[v]; }
    }
    for (size_t e = 0; e < m; ++e) {
      double sum = 0;
      for (auto p = eo[e]; p < eo[e + 1]; ++p) {
        auto v = ep[p];
        sum += rank[v] / static_cast<double>(vo[v + 1] - vo[v]);
      }
      erank[e] = eo[e + 1] > eo[e] ? sum / static_cast<double>(eo[e + 1] - eo[e]) : 0.0;
    }
    const double base = (1.0 - damping) / n + damping * dangling / n;
    for (size_t v = 0; v < n; ++v) {
      double sum = 0;
      for (auto p = vo[v]; p < vo[v + 1]; ++p) { sum += erank[vp[p]]; }
      next[v] = base + damping * sum;
    }
    std::swap(rank, next);
  }
  double diff = 0;
  for (size_t v = 0; v < n; ++v) { diff = std::max(diff, std::abs(rank[v] - static_cast<double>(device[v]))); }
  return diff;
}

int main(int argc, char** argv) {
  std::string path;
  float damping = 0.85f;
  float epsilon = 1e-6f;
  size_t max_iter = 100;
  bool check = false;
  size_t repeat = 1;
  IncidenceOptions input;
  RuntimeOptions runtime;
  CLI::App app{"SYgraph hypergraph PageRank example"};
  app.add_option("hypergraph", path, "Input file: COO pin list by default; -m, -b, --hgr or the extension pick another format")->required();
  configureIncidenceCLI(app, input);
  configureRuntimeCLI(app, runtime);
  app.add_option("--damping", damping, "Damping factor")->check(CLI::Range(0.0f, 1.0f));
  app.add_option("--epsilon", epsilon, "Stop when the L1 change of the ranks drops below this value")->check(CLI::NonNegativeNumber);
  app.add_option("--max-iter", max_iter, "Maximum number of iterations")->check(CLI::PositiveNumber);
  app.add_flag("-c,--validate", check, "Validate the ranks against a CPU implementation (unweighted hyperedges)");
  app.add_option("-r,--repeat", repeat, "Run PageRank this many times and report the median host time")->check(CLI::PositiveNumber);
  CLI11_PARSE(app, argc, argv);
  applyRuntimeOptions(runtime);

  sycl::queue q = makeQueue();
  printDeviceInfo(q, "[*] ");

  std::cerr << "[*] Reading " << path << std::endl;
  sygraph::graph::HypergraphProperties properties;
  auto incidence = readIncidence<float, uint, uint>(path, input, &properties);
  auto H = sygraph::graph::build::fromIncidence<sygraph::memory::space::device>(q, std::move(incidence), properties);
  std::cerr << "[*] " << H.getVertexCount() << " vertices, " << H.getHyperedgeCount() << " hyperedges, " << H.getPinCount() << " pins"
            << std::endl;

  sygraph::algorithms::HypergraphPR pr{H};
  HostTimer timer;
  size_t iterations = 0;
  std::vector<double> times;
  for (size_t r = 0; r < repeat; ++r) {
    pr.init(damping, epsilon, max_iter); // allocation and degrees, not timed
    if (r > 0) { clearProfilingOutput(); }
    timer.start(q);
    iterations = pr.run();
    timer.stop(q);
    times.push_back(timer.milliseconds());
  }
  if (repeat > 1) {
    std::sort(times.begin(), times.end());
    std::cout << "Median Host Time: " << std::fixed << std::setprecision(3) << times[times.size() / 2] << " ms (min " << times.front() << ", max "
              << times.back() << ", runs " << repeat << ")" << std::endl;
  }

  auto ranks = pr.getRanks();
  double total = std::accumulate(ranks.begin(), ranks.end(), 0.0);
  std::cout << "Iterations: " << iterations << ", rank sum: " << std::setprecision(6) << total << std::endl;

  bool ok = true;
  if (check) {
    auto start = std::chrono::high_resolution_clock::now();
    double diff = validate(H, ranks, damping, iterations);
    auto end = std::chrono::high_resolution_clock::now();
    ok = diff < 1e-5;
    std::cout << "Validation: [" << (ok ? successString() : failString()) << "] max diff " << std::scientific << diff << std::fixed
              << " | Validation Time: " << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << " ms" << std::endl;
  }

  printProfilingOutput(runtime);
  clearProfilingOutput();
  timer.print();
  return ok ? 0 : 1;
}
