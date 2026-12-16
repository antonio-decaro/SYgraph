#include "test_utils.hpp"

#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

// Bellman-Ford (delta 0 here) and delta-stepping with buckets narrower than, close to and wider than the edge weights.
template<typename GraphT>
void runAll(sycl::queue& q,
            GraphT& graph,
            const sygraph::tests::gen::csr_t& csr,
            std::initializer_list<uint> sources,
            std::initializer_list<uint> deltas = {0, 1, 50, 300, 5000}) {
  for (uint source : sources) {
    const auto expected = sygraph::tests::ref::dijkstra(csr, source);
    for (uint delta : deltas) {
      std::unique_ptr<sygraph::algorithms::SSSP<GraphT>> sssp;
      if (delta == 0) {
        sssp = std::make_unique<sygraph::algorithms::SSSP_BellmanFord<GraphT>>(graph);
      } else {
        sssp = std::make_unique<sygraph::algorithms::SSSP_DeltaStepping<GraphT>>(graph, delta);
      }
      sssp->init(source);
      sssp->run();
      assert(sssp->getDistances() == expected);
    }
  }
}

int main() {
  auto q = sygraph::tests::makeQueue();
  constexpr size_t n = 5000;
  const sygraph::graph::Properties undirected_props{.directed = false, .weighted = true};
  const sygraph::graph::Properties directed_props{.directed = true, .weighted = true};

  const auto undirected = sygraph::tests::gen::randomGraph(n, 4 * n, /*seed=*/43, /*directed=*/false, /*max_weight=*/1000);
  auto undirected_graph = sygraph::tests::buildGraph(q, undirected, undirected_props);
  runAll(q, undirected_graph, undirected, {0, n / 2});

  // Sparse enough that some vertices are unreachable.
  const auto directed = sygraph::tests::gen::randomGraph(n, 2 * n, /*seed=*/47, /*directed=*/true, /*max_weight=*/1000);
  auto directed_graph = sygraph::tests::buildGraph(q, directed, directed_props);
  runAll(q, directed_graph, directed, {0, n / 2});

  auto device_graph = sygraph::tests::buildGraph<sygraph::memory::space::device>(q, directed, directed_props);
  runAll(q, device_graph, directed, {1});

  // Unit weights on a high-diameter graph: every bucket of width 1 is one BFS level.
  const auto grid = sygraph::tests::gen::gridGraph(60, 40);
  auto grid_graph = sygraph::tests::buildGraph(q, grid, undirected_props);
  runAll(q, grid_graph, grid, {0, 1234}, {0, 1, 3});

  // Float weights (as the sssp example reads them), with a fractional delta.
  const auto small = sygraph::tests::gen::randomGraph(2000, 4000, /*seed=*/53, /*directed=*/true, /*max_weight=*/100);
  const auto& small_weights = small.getValues();
  sygraph::formats::CSR<float, uint, uint> float_csr(
      small.getRowOffsets(), small.getColumnIndices(), std::vector<float>(small_weights.begin(), small_weights.end()));
  auto float_graph = sygraph::graph::build::fromCSR<sygraph::memory::space::shared>(q, float_csr, directed_props);
  const auto expected = sygraph::tests::ref::dijkstra(small, 0);
  for (float delta : {0.0f, 0.5f, 7.5f, 1000.0f}) {
    using float_graph_t = decltype(float_graph);
    std::unique_ptr<sygraph::algorithms::SSSP<float_graph_t>> sssp;
    if (delta == 0.0f) {
      sssp = std::make_unique<sygraph::algorithms::SSSP_BellmanFord<float_graph_t>>(float_graph);
    } else {
      sssp = std::make_unique<sygraph::algorithms::SSSP_DeltaStepping<float_graph_t>>(float_graph, delta);
    }
    sssp->init(0);
    sssp->run();
    const auto distances = sssp->getDistances();
    for (size_t v = 0; v < distances.size(); ++v) {
      if (expected[v] == std::numeric_limits<uint>::max()) {
        assert(distances[v] == sygraph::algorithms::SSSP<float_graph_t>::unreachable());
      } else {
        assert(distances[v] == static_cast<float>(expected[v]));
      }
    }
  }

  // Delta-stepping rejects a bucket width that is not greater than 0; setDelta() changes it for the next run.
  for (float delta : {0.0f, -1.0f}) {
    bool thrown = false;
    try {
      sygraph::algorithms::SSSP_DeltaStepping rejecting(float_graph, delta);
    } catch (const std::invalid_argument&) { thrown = true; }
    assert(thrown);
  }
  sygraph::algorithms::SSSP_DeltaStepping changing(float_graph, 1.0f);
  changing.setDelta(4.0f);
  assert(changing.getDelta() == 4.0f);
  changing.init(0);
  changing.run();
  for (size_t v = 0; v < expected.size(); ++v) {
    if (expected[v] != std::numeric_limits<uint>::max()) { assert(changing.getDistance(v) == static_cast<float>(expected[v])); }
  }
}
