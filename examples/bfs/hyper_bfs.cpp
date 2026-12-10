/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#include <chrono>
#include <iostream>
#include <string>

#include "../include/utils.hpp"
#include <CLI/CLI.hpp>
#include <sycl/sycl.hpp>
#include <sygraph/sygraph.hpp>

int main(int argc, char** argv) {
  std::string path;
  uint source = 0;
  std::string direction = "push";
  float alpha = 20.0f;
  IncidenceOptions input;
  CLI::App app{"SYgraph hypergraph BFS example"};
  app.add_option("hypergraph", path, "Input file: COO pin list by default; -m, -b, --hgr or the extension pick another format")->required();
  configureIncidenceCLI(app, input);
  app.add_option("-s,--source", source, "Source vertex");
  app.add_option("--advance", direction, "Advance direction (push|pull|hybrid)")->check(CLI::IsMember({"push", "pull", "hybrid"}));
  app.add_option("--alpha", alpha, "Hybrid only: pull when the frontier holds more than side / alpha elements")->check(CLI::PositiveNumber);
  CLI11_PARSE(app, argc, argv);

  sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
  std::cerr << "[*] Device: " << q.get_device().get_info<sycl::info::device::name>() << std::endl;

  std::cerr << "[*] Reading " << path << std::endl;
  sygraph::graph::HypergraphProperties properties;
  auto incidence = readIncidence<float, uint, uint>(path, input, &properties);
  auto H = sygraph::graph::build::fromIncidence<sygraph::memory::space::device>(q, std::move(incidence), properties);
  std::cerr << "[*] " << H.getVertexCount() << " vertices, " << H.getHyperedgeCount() << " hyperedges, " << H.getPinCount() << " pins"
            << std::endl;

  sygraph::algorithms::HypergraphBFS bfs{H};
  bfs.init(source);
  auto start = std::chrono::high_resolution_clock::now();
  using bfs_direction = sygraph::algorithms::bfs_direction;
  auto d = direction == "pull" ? bfs_direction::pull : direction == "hybrid" ? bfs_direction::hybrid : bfs_direction::push;
  size_t levels = bfs.run(d, alpha);
  auto end = std::chrono::high_resolution_clock::now();

  auto vlevels = bfs.getVertexLevels();
  size_t reached = 0;
  for (auto l : vlevels) { reached += l != decltype(bfs)::unreached(); }
  std::cout << "Levels: " << levels << ", reached vertices: " << reached << "/" << vlevels.size() << ", pull hops: " << bfs.getPullHopCount()
            << std::endl;
  std::cout << "Time: " << std::chrono::duration<double, std::milli>(end - start).count() << " ms" << std::endl;
  return 0;
}
