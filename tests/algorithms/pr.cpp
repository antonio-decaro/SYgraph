#include "test_utils.hpp"

#include <cmath>
#include <numeric>
#include <vector>

using sygraph::algorithms::pr_direction;
using sygraph::tests::gen::csr_t;

constexpr int num_iterations = 50;

// Power iteration in double precision; the rank of the vertices without out-edges (or, if weighted, whose out-edges all
// weigh 0) is spread over all the vertices.
std::vector<double> referenceRanks(const csr_t& csr, bool weighted, double damping = 0.85) {
  const size_t n = csr.getRowOffsetsSize();
  const auto& offsets = csr.getRowOffsets();
  const auto& columns = csr.getColumnIndices();
  const auto& values = csr.getValues();
  auto weight = [&](size_t e) { return weighted ? static_cast<double>(values[e]) : 1.0; };

  std::vector<double> rank(n, 1.0 / n);
  for (int iter = 0; iter < num_iterations; ++iter) {
    std::vector<double> next(n, 0.0);
    double dangling = 0.0;
    for (size_t u = 0; u < n; ++u) {
      double out = 0.0;
      for (size_t e = offsets[u]; e < offsets[u + 1]; ++e) { out += weight(e); }
      if (out == 0.0) {
        dangling += rank[u];
        continue;
      }
      for (size_t e = offsets[u]; e < offsets[u + 1]; ++e) { next[columns[e]] += damping * rank[u] * weight(e) / out; }
    }
    for (auto& r : next) { r += (1.0 - damping + damping * dangling) / n; }
    rank = std::move(next);
  }
  return rank;
}

// Runs a fixed number of iterations (epsilon = 0 never converges), so the ranks can be compared step by step with the
// reference. The tolerance is relative because ranks are in the order of 1 / n.
template<typename GraphT>
auto expectRanks(GraphT& graph, const std::vector<double>& expected, bool weighted, pr_direction direction) {
  sygraph::algorithms::PR pr(graph);
  pr.init(weighted);
  const auto details = pr.run(direction, /*damping=*/0.85f, /*epsilon=*/0.0f, num_iterations);
  const auto ranks = pr.getRanks();
  assert(details.iterations == num_iterations);
  assert(details.push_steps.size() + details.pull_steps.size() == num_iterations);
  assert(ranks.size() == expected.size());
  for (size_t v = 0; v < expected.size(); ++v) { assert(std::abs(ranks[v] - expected[v]) <= 1e-3 * expected[v]); }
  return details;
}

template<typename GraphT>
void expectAllDirections(GraphT& graph, const std::vector<double>& expected, bool weighted, bool power_law) {
  assert(expectRanks(graph, expected, weighted, pr_direction::push).pull_steps.empty());
  assert(expectRanks(graph, expected, weighted, pr_direction::pull).push_steps.empty());

  // Hybrid only pushes on power-law graphs; otherwise it switches to pull halfway (alpha = 0.5).
  const auto hybrid = expectRanks(graph, expected, weighted, pr_direction::hybrid);
  assert(hybrid.power_law_detected == power_law);
  assert(hybrid.pull_steps.size() == (power_law ? 0 : num_iterations / 2));

  // Probe times one push and one pull iteration before choosing.
  const auto probe = expectRanks(graph, expected, weighted, pr_direction::probe);
  assert(probe.push_steps.contains(0) && probe.pull_steps.contains(1));
}

int main() {
  auto q = sygraph::tests::makeQueue();
  const sygraph::graph::Properties directed_props{.directed = true, .weighted = true};
  const sygraph::graph::Properties undirected_props{.directed = false, .weighted = true};

  // Directed and sparse: push and pull read different CSRs, and many vertices have no out-edges.
  constexpr size_t n = 5000;
  const auto directed = sygraph::tests::gen::randomGraph(n, 2 * n, /*seed=*/59, /*directed=*/true, /*max_weight=*/4);
  auto directed_graph = sygraph::tests::buildGraph(q, directed, directed_props);
  auto device_graph = sygraph::tests::buildGraph<sygraph::memory::space::device>(q, directed, directed_props);
  for (const bool weighted : {false, true}) {
    const auto expected = referenceRanks(directed, weighted);
    expectAllDirections(directed_graph, expected, weighted, /*power_law=*/false);
    expectAllDirections(device_graph, expected, weighted, /*power_law=*/false);
  }

  // Undirected: a hub linked to half of the vertices, a path through them, and isolated vertices. Some edges weigh 0,
  // including the only edge of the last vertex of the path.
  constexpr uint hub_n = 2000;
  std::vector<sygraph::tests::gen::Edge> edges;
  for (uint v = 1; v < hub_n / 2; ++v) {
    edges.push_back({0, v, v % 4});
    edges.push_back({v, v + 1, v % 3});
  }
  const auto hub = sygraph::tests::gen::csrFromEdges(hub_n, std::move(edges), /*directed=*/false);
  auto hub_graph = sygraph::tests::buildGraph(q, hub, undirected_props);
  for (const bool weighted : {false, true}) {
    expectAllDirections(hub_graph, referenceRanks(hub, weighted), weighted, /*power_law=*/true);
  }

  // Default parameters: stops before max_iter and the ranks still sum to 1.
  sygraph::algorithms::PR pr(directed_graph);
  pr.init();
  assert(pr.run().iterations < 100);
  const auto ranks = pr.getRanks();
  assert(std::abs(std::accumulate(ranks.begin(), ranks.end(), 0.0) - 1.0) < 1e-3);
}
