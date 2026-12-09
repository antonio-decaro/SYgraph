#include <cmath>
#include <numeric>
#include <queue>
#include <random>
#include <tuple>
#include <vector>

#include "hypergraph_fixtures.hpp"
#include "test_utils.hpp"

using namespace sygraph::tests::hyper;
using space = sygraph::memory::space;
namespace alg = sygraph::algorithms;
using Pin = std::tuple<uint, uint, float>;

// A random hypergraph with a few isolated vertices and an empty hyperedge, so that unreached paths are exercised.
std::vector<Pin> randomPins(uint n, uint m, uint seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<uint> card(1, 12);
  std::uniform_int_distribution<uint> vertex(0, n - 11); // the last 10 vertices stay isolated
  std::vector<Pin> pins;
  for (uint e = 0; e + 1 < m; ++e) { // the last hyperedge stays empty
    uint c = e % 50 == 0 ? 300 : card(rng); // a few large hyperedges
    for (uint i = 0; i < c; ++i) { pins.emplace_back(vertex(rng), e, 1.0f); }
  }
  return pins;
}

struct Cpu {
  std::vector<std::vector<uint>> v2e, e2v;
  Cpu(const auto& H) {
    auto& csr = H.getIncidence();
    auto& csc = H.getTransposedIncidence();
    v2e.resize(H.getVertexCount());
    e2v.resize(H.getHyperedgeCount());
    for (uint v = 0; v < H.getVertexCount(); ++v) {
      for (auto i = csr.getRowOffsets()[v]; i < csr.getRowOffsets()[v + 1]; ++i) { v2e[v].push_back(csr.getColumnIndices()[i]); }
    }
    for (uint e = 0; e < H.getHyperedgeCount(); ++e) {
      for (auto i = csc.getRowOffsets()[e]; i < csc.getRowOffsets()[e + 1]; ++i) { e2v[e].push_back(csc.getColumnIndices()[i]); }
    }
  }

  std::vector<double> pagerank(const std::vector<double>& w, double d, int iters) const {
    size_t n = v2e.size();
    std::vector<double> rank(n, 1.0 / n), dw(n, 0), er(e2v.size());
    for (size_t v = 0; v < n; ++v) {
      for (uint e : v2e[v]) { dw[v] += w[e]; }
    }
    for (int it = 0; it < iters; ++it) {
      double dangling = 0;
      for (size_t v = 0; v < n; ++v) {
        if (dw[v] == 0) { dangling += rank[v]; }
      }
      for (size_t e = 0; e < e2v.size(); ++e) {
        double s = 0;
        for (uint v : e2v[e]) { s += rank[v] / dw[v]; }
        er[e] = e2v[e].empty() ? 0 : w[e] * s / e2v[e].size();
      }
      std::vector<double> next(n);
      for (size_t v = 0; v < n; ++v) {
        double s = 0;
        for (uint e : v2e[v]) { s += er[e]; }
        next[v] = (1 - d) / n + d * s + d * dangling / n;
      }
      rank = next;
    }
    return rank;
  }
};

void testSmall(sycl::queue& q) {
  auto H = sygraph::graph::build::fromIncidence<space::shared>(q, readSmall());

  alg::HypergraphBFS bfs{H};
  for (auto d : {alg::bfs_direction::push, alg::bfs_direction::pull, alg::bfs_direction::hybrid}) {
    bfs.init(0);
    assert(bfs.run(d) == 4);
    assert(bfs.getVertexLevels() == small_vertex_levels);
    assert(bfs.getHyperedgeLevels() == small_hyperedge_levels);
    assert((d == alg::bfs_direction::pull) == (bfs.getPullHopCount() == 8));
  }

  alg::HypergraphCC cc{H};
  cc.init();
  cc.run();
  assert(cc.getVertexLabels() == std::vector<uint>(6, 5));
  assert(cc.getHyperedgeLabels() == std::vector<uint>(4, 5));

  alg::HypergraphPR pr{H};
  pr.init(0.85f, 1e-7f, 200);
  pr.run();
  auto ranks = pr.getRanks();
  auto ref = Cpu{H}.pagerank(std::vector<double>(4, 1.0), 0.85, 200);
  double sum = 0;
  for (size_t v = 0; v < ranks.size(); ++v) {
    assert(std::abs(ranks[v] - ref[v]) < 1e-5);
    sum += ranks[v];
  }
  assert(std::abs(sum - 1.0) < 1e-4);
}

void testRandom(sycl::queue& q) {
  const uint n = 2000, m = 600;
  auto pins = randomPins(n, m, 42);
  std::vector<float> hw(m);
  std::mt19937 rng(7);
  for (auto& w : hw) { w = 1.0f + static_cast<float>(rng() % 4); }
  sygraph::graph::HypergraphProperties props{.weighted_pins = false, .weighted_hyperedges = true};
  auto H = sygraph::graph::build::fromIncidence<space::shared>(q, sygraph::formats::fromPins<float, uint, uint>(n, m, pins, props, hw));
  Cpu cpu{H};

  // BFS against the graph BFS on the bipartite graph (vertex distances are twice the levels).
  auto G = sygraph::graph::build::toBipartiteGraph(H);
  sygraph::algorithms::BFS gbfs{G};
  gbfs.init(std::get<0>(pins.front()));
  gbfs.run();
  auto dist = gbfs.getDistances();
  alg::HypergraphBFS bfs{H};
  bfs.init(std::get<0>(pins.front()));
  bfs.run();
  auto vl = bfs.getVertexLevels();
  auto el = bfs.getHyperedgeLevels();
  const auto unreached_dist = G.getVertexCount() + 1;
  for (uint v = 0; v < n; ++v) {
    assert(vl[v] == alg::HypergraphBFS<decltype(H)>::unreached() ? dist[v] == unreached_dist : dist[v] == 2 * vl[v]);
  }
  for (uint e = 0; e < m; ++e) {
    assert(el[e] == alg::HypergraphBFS<decltype(H)>::unreached() ? dist[n + e] == unreached_dist : dist[n + e] == 2 * el[e] + 1);
  }
  for (uint v = n - 10; v < n; ++v) { assert(vl[v] == alg::HypergraphBFS<decltype(H)>::unreached()); }

  // Pull and hybrid give the same levels as push; hybrid pulls on the dense levels of this hypergraph.
  for (auto d : {alg::bfs_direction::pull, alg::bfs_direction::hybrid}) {
    bfs.init(std::get<0>(pins.front()));
    bfs.run(d);
    assert(bfs.getVertexLevels() == vl);
    assert(bfs.getHyperedgeLevels() == el);
    assert(bfs.getPullHopCount() > 0);
  }

  // CC against a CPU union-find: same partition, and the label is the largest vertex id of the component.
  std::vector<uint> parent(n);
  std::iota(parent.begin(), parent.end(), 0);
  auto find = [&](uint x) {
    while (parent[x] != x) { x = parent[x] = parent[parent[x]]; }
    return x;
  };
  for (const auto& vs : cpu.e2v) {
    for (size_t i = 1; i < vs.size(); ++i) { parent[find(vs[i])] = find(vs[0]); }
  }
  std::vector<uint> largest(n, 0);
  for (uint v = 0; v < n; ++v) { largest[find(v)] = std::max(largest[find(v)], v); }
  alg::HypergraphCC cc{H};
  cc.init();
  cc.run();
  auto vlab = cc.getVertexLabels();
  auto elab = cc.getHyperedgeLabels();
  for (uint v = 0; v < n; ++v) { assert(vlab[v] == largest[find(v)]); }
  for (uint e = 0; e < m; ++e) { assert(cpu.e2v[e].empty() ? elab[e] == alg::HypergraphCC<decltype(H)>::unlabeled() : elab[e] == vlab[cpu.e2v[e][0]]); }

  // PageRank with hyperedge weights and dangling (isolated) vertices against a CPU reference.
  alg::HypergraphPR pr{H};
  pr.init(0.85f, 0.0f, 50);
  assert(pr.run() == 50);
  auto ranks = pr.getRanks();
  auto ref = cpu.pagerank(std::vector<double>(hw.begin(), hw.end()), 0.85, 50);
  double sum = 0;
  for (uint v = 0; v < n; ++v) {
    assert(std::abs(ranks[v] - ref[v]) < 1e-5 + 1e-3 * ref[v]);
    sum += ranks[v];
  }
  assert(std::abs(sum - 1.0) < 1e-3);
}

int main() {
  auto q = sygraph::tests::makeQueue();
  testSmall(q);
  testRandom(q);
  return 0;
}
