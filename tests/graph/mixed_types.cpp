#include "test_utils.hpp"

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <vector>

// A graph whose index type (32-bit vertex ids) and offset type (64-bit edge ids) differ must build, expose the right
// types, and give the same results as the reference implementations in every operator and algorithm.

using namespace sygraph;
namespace gen = sygraph::tests::gen;
namespace ref = sygraph::tests::ref;
using fv = frontier::frontier_view;
using ft = frontier::frontier_type;
using lb = operators::load_balancer;
using operators::direction;

using mixed_csr_t = formats::CSR<uint, uint32_t, uint64_t>;

mixed_csr_t widen(const gen::csr_t& csr) {
  std::vector<uint64_t> offsets(csr.getRowOffsets().begin(), csr.getRowOffsets().end());
  return mixed_csr_t(offsets, csr.getColumnIndices(), csr.getValues());
}

template<typename A, typename B>
void expectEqual(const A& got, const B& expected) {
  assert(got.size() == expected.size());
  for (size_t i = 0; i < got.size(); ++i) { assert(static_cast<double>(got[i]) == static_cast<double>(expected[i])); }
}

template<typename GraphT>
void checkStorage(GraphT& G, const gen::csr_t& csr) {
  using dev_t = decltype(G.getDeviceGraph());
  static_assert(std::is_same_v<typename GraphT::vertex_t, uint32_t>);
  static_assert(std::is_same_v<typename GraphT::edge_t, uint64_t>);
  static_assert(std::is_same_v<decltype(std::declval<dev_t>().getRowOffsets()), uint64_t*>);
  static_assert(std::is_same_v<decltype(std::declval<dev_t>().getColumnIndices()), uint32_t*>);
  static_assert(std::is_same_v<decltype(std::declval<dev_t>().getFirstEdge(0)), uint64_t>);

  auto& q = G.getQueue();
  const size_t n = G.getVertexCount();
  const size_t m = G.getEdgeCount();
  std::vector<uint64_t> first_edges(n);
  std::vector<uint32_t> columns(m);
  auto* first_edges_dev = sycl::malloc_device<uint64_t>(n, q);
  auto g = G.getDeviceGraph();
  q.parallel_for(sycl::range<1>{n}, [=](sycl::id<1> v) { first_edges_dev[v] = g.getFirstEdge(v); }).wait();
  q.copy(first_edges_dev, first_edges.data(), n).wait();
  q.copy(g.getColumnIndices(), columns.data(), m).wait();
  sycl::free(first_edges_dev, q);

  for (size_t v = 0; v < n; ++v) { assert(first_edges[v] == csr.getRowOffsets()[v]); }
  assert(columns == csr.getColumnIndices());
}

// One advance from every 7th vertex. Push collects their neighbours; pull collects the vertices outside the frontier
// with a neighbour inside it (the graph is undirected, so the inverse graph is the graph itself).
template<lb L, direction Dir, typename GraphT>
void checkAdvance(GraphT& G, const gen::csr_t& csr) {
  auto& q = G.getQueue();
  auto in = frontier::makeFrontier<fv::vertex, ft::mlb>(q, G);
  auto out = frontier::makeFrontier<fv::vertex, ft::mlb>(q, G);
  const size_t n = G.getVertexCount();
  std::vector<bool> in_set(n);
  for (size_t v = 0; v < n; v += 7) {
    in.insert(v);
    in_set[v] = true;
  }

  operators::advance::frontier<Dir, L, fv::vertex, fv::vertex>(G, in, out, [=](auto, auto, auto, auto) { return true; }).waitAndThrow();

  std::vector<bool> expected(n);
  const auto& offsets = csr.getRowOffsets();
  const auto& columns = csr.getColumnIndices();
  for (size_t u = 0; u < n; ++u) {
    for (auto e = offsets[u]; e < offsets[u + 1]; ++e) {
      if constexpr (Dir == direction::push) {
        if (in_set[u]) { expected[columns[e]] = true; }
      } else {
        if (!in_set[u] && in_set[columns[e]]) { expected[u] = true; }
      }
    }
  }
  for (size_t v = 0; v < n; ++v) { assert(out.check(v) == expected[v]); }
}

int main() {
  auto q = tests::makeQueue();

  // Undirected, unweighted: storage, advance, BFS, CC, TC, BC, PR, k-core.
  const auto ucsr = gen::randomGraph(1000, 6000, 42, /*directed=*/false);
  graph::Properties uprops;
  uprops.directed = false;
  auto G = graph::build::fromCSR<memory::space::shared>(q, widen(ucsr), uprops);
  auto G_same = graph::build::fromCSR<memory::space::shared>(q, ucsr, uprops);

  checkStorage(G, ucsr);

  checkAdvance<lb::workgroup_mapped, direction::push>(G, ucsr);
  checkAdvance<lb::workgroup_mapped, direction::pull>(G, ucsr);
  checkAdvance<lb::bucketing, direction::push>(G, ucsr);
  checkAdvance<lb::bucketing, direction::pull>(G, ucsr);

  for (uint source : {0u, 17u, 999u}) {
    const auto expected = ref::bfs(ucsr, source);
    for (auto dir : {algorithms::bfs_direction::push, algorithms::bfs_direction::pull, algorithms::bfs_direction::hybrid}) {
      algorithms::BFS bfs(G);
      bfs.init(source);
      bfs.run(dir);
      expectEqual(bfs.getDistances(), expected);
    }
  }

  {
    algorithms::CC cc(G);
    cc.init(0);
    cc.run();
    expectEqual(cc.getLabels(), ref::ccMaxLabel(ucsr));
  }

  {
    algorithms::TC tc(G);
    tc.init();
    tc.run();
    assert(tc.getNumTriangles() == ref::triangles(ucsr));
  }

  {
    algorithms::BC bc(G);
    bc.init(5);
    bc.run();
    const auto got = bc.getCentrality();
    const auto expected = ref::brandes(ucsr, 5);
    assert(got.size() == expected.size());
    for (size_t i = 0; i < got.size(); ++i) { assert(std::abs(got[i] - expected[i]) <= 1e-3 * std::max(1.0, std::abs(expected[i]))); }
  }

  // PR and k-core: the mixed-type graph must match the same graph built with a single index/offset type.
  {
    algorithms::PR mixed(G);
    mixed.init();
    mixed.run();
    algorithms::PR same(G_same);
    same.init();
    same.run();
    const auto a = mixed.getRanks();
    const auto b = same.getRanks();
    assert(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i) { assert(std::abs(a[i] - b[i]) <= 1e-5f); }
  }

  {
    algorithms::KCORE mixed(G);
    mixed.init();
    mixed.run();
    algorithms::KCORE same(G_same);
    same.init();
    same.run();
    expectEqual(mixed.getCoreNumbers(), same.getCoreNumbers());
  }

  // Directed, weighted: SSSP.
  const auto dcsr = gen::randomGraph(1000, 6000, 7, /*directed=*/true, /*max_weight=*/9);
  graph::Properties dprops;
  dprops.directed = true;
  dprops.weighted = true;
  auto D = graph::build::fromCSR<memory::space::shared>(q, widen(dcsr), dprops);
  for (uint source : {0u, 123u}) {
    algorithms::SSSP_BellmanFord sssp(D);
    sssp.init(source);
    sssp.run();
    expectEqual(sssp.getDistances(), ref::dijkstra(dcsr, source));
  }

  std::cout << "Mixed index/offset types: all checks passed" << std::endl;
}
