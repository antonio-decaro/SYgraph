/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#include <chrono>
#include <iostream>
#include <string>

#include <CLI/CLI.hpp>
#include <sycl/sycl.hpp>
#include <sygraph/hypergraph.hpp>

int main(int argc, char** argv) {
  std::string path;
  uint source = 0;
  CLI::App app{"SYgraph hypergraph BFS example"};
  app.add_option("hypergraph", path, "Input file: .hgr (hMETIS), .mtx (rows = vertices) or .pins (COO pin list)")->required();
  app.add_option("-s,--source", source, "Source vertex");
  CLI11_PARSE(app, argc, argv);

  sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
  std::cerr << "[*] Device: " << q.get_device().get_info<sycl::info::device::name>() << std::endl;

  std::cerr << "[*] Reading " << path << std::endl;
  auto incidence = sygraph::hypergraph::io::fromFile<float, uint, uint>(path);
  auto H = sygraph::hypergraph::build::fromIncidence<sygraph::memory::space::device>(q, std::move(incidence));
  std::cerr << "[*] " << H.getVertexCount() << " vertices, " << H.getHyperedgeCount() << " hyperedges, " << H.getPinCount() << " pins"
            << std::endl;

  sygraph::hypergraph::algorithms::BFS bfs{H};
  bfs.init(source);
  auto start = std::chrono::high_resolution_clock::now();
  size_t levels = bfs.run();
  auto end = std::chrono::high_resolution_clock::now();

  auto vlevels = bfs.getVertexLevels();
  size_t reached = 0;
  for (auto l : vlevels) { reached += l != decltype(bfs)::unreached(); }
  std::cout << "Levels: " << levels << ", reached vertices: " << reached << "/" << vlevels.size() << std::endl;
  std::cout << "Time: " << std::chrono::duration<double, std::milli>(end - start).count() << " ms" << std::endl;
  return 0;
}
