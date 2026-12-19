/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
// s-connected components the way a graph framework computes them: materialise the s-line graph (one node per
// hyperedge, an edge when two hyperedges share at least s vertices), then run graph connected components on it.
// The s-line graph is built on the GPU by two passes of the s-overlap operator (count, then write), copied to the host,
// turned into a symmetric CSR and loaded back as a graph; the hypergraph is freed before the graph is built.
// Every step is timed; "Total Host Time" is their sum. With --algo bfs it runs graph BFS from --source (a hyperedge,
// i.e. an s-line graph node) instead of CC: s-BFS on the materialised s-line graph. "Conversion Time" is the s-line
// graph build, the CSR and the upload, "Compute Time" the graph algorithm.
#include <algorithm>
#include <chrono>
#include <iostream>
#include <regex>
#include <string>
#include <vector>

#include "../include/utils.hpp"
#include <CLI/CLI.hpp>
#include <sycl/sycl.hpp>
#include <sygraph/algorithms/s_line.hpp>
#include <sygraph/sygraph.hpp>

namespace {
double since(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }

void printComponents(const std::vector<uint32_t>& labels) {
  std::vector<uint32_t> sorted = labels;
  std::sort(sorted.begin(), sorted.end());
  size_t total = 0, nontrivial = 0;
  for (size_t i = 0; i < sorted.size();) {
    size_t j = i;
    while (j < sorted.size() && sorted[j] == sorted[i]) { ++j; }
    ++total;
    nontrivial += j - i > 1;
    i = j;
  }
  std::cout << "s-components: " << total << ", non-trivial: " << nontrivial << std::endl;
}
} // namespace

int main(int argc, char** argv) {
  std::string path;
  uint32_t s = 2;
  std::string algo = "cc";
  uint32_t source = 0;
  IncidenceOptions input;
  RuntimeOptions runtime;
  CLI::App app{"s-connected components on the materialised s-line graph (graph CC)"};
  app.add_option("hypergraph", path, "Input file: COO pin list by default; -m, -b, --hgr or the extension pick another format")->required();
  configureIncidenceCLI(app, input);
  configureRuntimeCLI(app, runtime);
  app.add_option("-s", s, "Overlap threshold s")->check(CLI::PositiveNumber);
  app.add_option("--algo", algo, "cc | bfs")->check(CLI::IsMember({"cc", "bfs"}));
  app.add_option("--source", source, "bfs only: source hyperedge");
  CLI11_PARSE(app, argc, argv);
  applyRuntimeOptions(runtime);

  sycl::queue q = makeQueue();
  printDeviceInfo(q, "[*] ");
  std::cerr << "[*] Reading " << path << std::endl;
  sygraph::graph::HypergraphProperties properties;
  auto incidence = readIncidence<float, uint, uint>(path, input, &properties);

  size_t m = 0;
  std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> edges;
  double t_build = 0;
  {
    auto H = sygraph::graph::build::fromIncidence<sygraph::memory::space::device>(q, std::move(incidence), properties);
    m = H.getHyperedgeCount();
    std::cerr << "[*] " << H.getVertexCount() << " vertices, " << m << " hyperedges, " << H.getPinCount() << " pins, s = " << s << std::endl;
    q.wait();
    auto t0 = std::chrono::steady_clock::now();
    try {
      edges = sygraph::algorithms::sLineGraph(H, s);
    } catch (const std::length_error& e) {
      std::smatch match;
      std::string what = e.what();
      if (std::regex_search(what, match, std::regex("\\((\\d+) edges\\)"))) { std::cout << "Projected s-line edges: " << match[1] << std::endl; }
      std::cout << "OOM: " << what << std::endl;
      return 3;
    }
    t_build = since(t0);
  } // the hypergraph is released here
  std::cout << "s-line edges: " << edges.size() << std::endl;

  // Symmetric CSR on the host, every edge in both directions.
  auto t1 = std::chrono::steady_clock::now();
  std::vector<uint32_t> offsets(m + 1, 0);
  for (const auto& [f, e, c] : edges) {
    ++offsets[f + 1];
    ++offsets[e + 1];
  }
  for (size_t i = 0; i < m; ++i) { offsets[i + 1] += offsets[i]; }
  if (static_cast<uint64_t>(2) * edges.size() > UINT32_MAX) {
    std::cout << "Projected s-line edges: " << edges.size() << std::endl << "OOM: more than 2^32 directed edges" << std::endl;
    return 3;
  }
  std::vector<uint32_t> columns(2 * edges.size());
  {
    std::vector<uint32_t> pos(offsets.begin(), offsets.end() - 1);
    for (const auto& [f, e, c] : edges) {
      columns[pos[f]++] = e;
      columns[pos[e]++] = f;
    }
  }
  std::vector<uint32_t> values(columns.size(), 1);
  edges.clear();
  edges.shrink_to_fit();
  sygraph::formats::CSR<uint32_t, uint32_t, uint32_t> csr(std::move(offsets), std::move(columns), std::move(values));
  double t_csr = since(t1);

  auto t2 = std::chrono::steady_clock::now();
  sygraph::graph::Properties gp;
  gp.directed = false;
  gp.weighted = false;
  auto G = sygraph::graph::build::fromCSR<sygraph::memory::space::device>(q, csr, gp);
  q.wait();
  double t_upload = since(t2);

  double t_algo = 0;
  if (algo == "cc") {
    sygraph::algorithms::CC cc{G};
    cc.init(0);
    auto t3 = std::chrono::steady_clock::now();
    cc.run();
    q.wait();
    t_algo = since(t3);
    printComponents(cc.getLabels());
    std::cout << "s-line build: " << t_build << " ms, CSR: " << t_csr << " ms, upload: " << t_upload << " ms, graph CC: " << t_algo << " ms" << std::endl;
  } else {
    if (source >= m) {
      std::cerr << "source " << source << " out of range" << std::endl;
      return 1;
    }
    sygraph::algorithms::BFS bfs{G};
    bfs.init(source);
    auto t3 = std::chrono::steady_clock::now();
    auto details = bfs.run(sygraph::algorithms::bfs_direction::hybrid);
    q.wait();
    t_algo = since(t3);
    auto distances = bfs.getDistances();
    size_t reached = std::count_if(distances.begin(), distances.end(), [&](auto d) { return d != m + 1; });
    std::cout << "source hyperedge: " << source << ", levels: " << details.iterations << ", reached hyperedges: " << reached << "/" << m << std::endl;
    std::cout << "s-line build: " << t_build << " ms, CSR: " << t_csr << " ms, upload: " << t_upload << " ms, graph BFS: " << t_algo << " ms" << std::endl;
  }
  std::cout << "Conversion Time: " << t_build + t_csr + t_upload << " ms" << std::endl;
  std::cout << "Compute Time: " << t_algo << " ms" << std::endl;
  std::cout << "Total Host Time: " << t_build + t_csr + t_upload + t_algo << " ms" << std::endl;
  printProfilingOutput(runtime);
  clearProfilingOutput();
  return 0;
}
