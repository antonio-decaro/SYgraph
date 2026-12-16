/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#include "../include/utils.hpp"
#include <CLI/CLI.hpp>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <queue>
#include <random>
#include <string>
#include <sycl/sycl.hpp>
#include <sygraph/sygraph.hpp>
#include <utility>
#include <vector>

template<typename VertexT, typename WeightT>
class Prioritize {
public:
  bool operator()(std::pair<VertexT, WeightT>& p1, std::pair<VertexT, WeightT>& p2) { return p1.second > p2.second; }
};

template<typename GraphT, typename BenchT>
bool validate(const GraphT& graph, BenchT& sssp, uint source) {
  using vertex_t = typename GraphT::vertex_t;
  using weight_t = typename GraphT::weight_t;
  using edge_t = typename GraphT::edge_t;
  auto* row_offsets = graph.getRowOffsets();
  auto* column_indices = graph.getColumnIndices();
  auto* nonzero_values = graph.getValues();

  std::vector<weight_t> distances(graph.getVertexCount(), BenchT::unreachable());
  distances[source] = 0;

  std::priority_queue<std::pair<vertex_t, weight_t>, std::vector<std::pair<vertex_t, weight_t>>, Prioritize<vertex_t, weight_t>> pq;
  pq.push(std::make_pair(source, 0.0));

  while (!pq.empty()) {
    std::pair<vertex_t, weight_t> curr = pq.top();
    pq.pop();

    vertex_t curr_node = curr.first;
    weight_t curr_dist = curr.second;

    vertex_t start = row_offsets[curr_node];
    vertex_t end = row_offsets[curr_node + 1];

    for (vertex_t offset = start; offset < end; offset++) {
      vertex_t neib = column_indices[offset];
      weight_t new_dist = curr_dist + nonzero_values[offset];
      if (new_dist < distances[neib]) {
        distances[neib] = new_dist;
        pq.push(std::make_pair(neib, new_dist));
      }
    }
  }

  const auto computed = sssp.getDistances();
  for (auto i = 0; i < graph.getVertexCount(); i++) {
    if (distances[i] != computed[i]) {
      std::cerr << "Mismatch at vertex " << i << " | Expected: " << distances[i] << " | Got: " << computed[i] << std::endl;
      return false;
    }
  }

  return true;
}

int main(int argc, char** argv) {
  using type_t = unsigned int;
  GraphOptions opts;
  CLI::App app{"SYgraph example"};
  auto source_option = configureBaseCLI(app, opts);
  std::string algorithm = "bellman-ford";
  float delta = 32;
  app.add_option("--algorithm", algorithm, "Select the SSSP algorithm (bellman-ford|delta-stepping)")
      ->check(CLI::IsMember({"bellman-ford", "delta-stepping"}, CLI::ignore_case));
  auto* delta_option = app.add_option("--delta", delta, "Bucket width of delta-stepping (default: 32)")->check(CLI::PositiveNumber);
  CLI11_PARSE(app, argc, argv);
  finalizeGraphOptions(opts, source_option);
  std::transform(algorithm.begin(), algorithm.end(), algorithm.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  const bool delta_stepping = algorithm == "delta-stepping";
  if (!delta_stepping && delta_option->count() > 0) {
    std::cerr << "--delta applies only to --algorithm delta-stepping" << std::endl;
    return 1;
  }

  std::cerr << "[*] Reading CSR" << std::endl;
  sygraph::graph::Properties properties;
  auto csr = readCSR<float, type_t, type_t>(opts, &properties);

  sycl::queue q = makeQueue();

  std::cerr << "[*] Building Graph" << std::endl;
  auto G = sygraph::graph::build::fromCSR<graph_location>(q, csr, properties);
  printGraphInfo(G);
  size_t size = G.getVertexCount();

  using graph_t = decltype(G);
  std::unique_ptr<sygraph::algorithms::SSSP<graph_t>> sssp;
  if (delta_stepping) {
    sssp = std::make_unique<sygraph::algorithms::SSSP_DeltaStepping<graph_t>>(G, delta);
  } else {
    sssp = std::make_unique<sygraph::algorithms::SSSP_BellmanFord<graph_t>>(G);
  }
  if (opts.random_source) { opts.source = getRandomSource(size); }
  type_t sssp_source = static_cast<type_t>(opts.source);
  sssp->init(sssp_source);

  std::cout << "[*] Running SSSP (" << algorithm;
  if (delta_stepping) { std::cout << ", delta " << delta; }
  std::cout << ") on source " << opts.source << std::endl;
  HostTimer timer;
  timer.start(q);
  sssp->run();
  timer.stop(q);

  std::cerr << "[!] Done" << std::endl;

  if (opts.validate) {
    std::cout << "Validation: [";
    auto validation_start = std::chrono::high_resolution_clock::now();
    if (!validate(G, *sssp, opts.source)) {
      std::cout << failString();
    } else {
      std::cout << successString();
    }
    std::cout << "] | ";
    auto validation_end = std::chrono::high_resolution_clock::now();
    std::cout << "Validation Time: " << std::chrono::duration_cast<std::chrono::milliseconds>(validation_end - validation_start).count() << " ms"
              << std::endl;
  }

  if (opts.print_output) {
    std::cout << std::left;
    std::cout << std::setw(10) << "Vertex" << std::setw(10) << "Distance" << std::endl;
    for (size_t i = 0; i < G.getVertexCount(); i++) {
      auto distance = sssp->getDistance(i);
      if (distance != size + 1) { std::cout << std::setw(10) << i << std::setw(10) << distance << std::endl; }
    }
  }

  printProfilingOutput(opts);
  timer.print();
  // Profiling events must be released before queue/runtime teardown at exit.
  clearProfilingOutput();
}
