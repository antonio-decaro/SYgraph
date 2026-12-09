#include <stdexcept>
#include <vector>

#include "hypergraph_fixtures.hpp"
#include "test_utils.hpp"

using namespace sygraph::tests::hyper;
using space = sygraph::memory::space;
using fv = sygraph::frontier::frontier_view;
using ft = sygraph::frontier::frontier_type;
using lb = sygraph::operators::load_balancer;
using dir = sygraph::operators::direction;
namespace advance = sygraph::operators::advance;

template<typename F>
std::vector<uint> members(const F& f, size_t n) {
  std::vector<uint> out;
  for (uint i = 0; i < n; ++i) {
    if (f.check(i)) { out.push_back(i); }
  }
  return out;
}

template<lb Lb>
void testRectangularPull(sycl::queue& q) {
  auto H = sygraph::graph::build::fromIncidence<space::shared>(q, readSmall());
  auto vf = sygraph::frontier::makeFrontier<fv::vertex, ft::mlb>(q, H.vertices());
  auto cand = sygraph::frontier::makeFrontier<fv::vertex, ft::mlb>(q, H.hyperedges());
  auto ef = sygraph::frontier::makeFrontier<fv::vertex, ft::mlb>(q, H.hyperedges());

  // Hyperedges pulling from vertices {1, 3}: e0 and e3 contain 1, e1 and e2 contain 3; e2 is not a candidate.
  vf.insert(1);
  vf.insert(3);
  for (uint e : {0u, 1u, 3u}) { cand.insert(e); }
  advance::frontier<dir::pull, Lb, fv::vertex, fv::vertex>(H.vertices(), vf, cand, ef, [](auto, auto, auto, auto) { return true; })
      .waitAndThrow();
  assert((members(ef, 4) == std::vector<uint>{0, 1, 3}));

  // Vertices pulling from hyperedge {2} = {3, 4, 5}, all candidates; the functor sees (vertex, hyperedge).
  auto ef2 = sygraph::frontier::makeFrontier<fv::vertex, ft::mlb>(q, H.hyperedges());
  auto vcand = sygraph::frontier::makeFrontier<fv::vertex, ft::mlb>(q, H.vertices());
  auto vout = sygraph::frontier::makeFrontier<fv::vertex, ft::mlb>(q, H.vertices());
  ef2.insert(2);
  for (uint v = 0; v < 6; ++v) { vcand.insert(v); }
  advance::frontier<dir::pull_all, Lb, fv::vertex, fv::vertex>(
      H.hyperedges(), ef2, vcand, vout, [](auto v, auto e, auto, auto) { return e == 2 && v != 4; })
      .waitAndThrow();
  assert((members(vout, 6) == std::vector<uint>{3, 5}));

  // A pull without candidates cannot run on a rectangular adjacency.
  bool thrown = false;
  try {
    advance::frontier<dir::pull, Lb, fv::vertex, fv::vertex>(H.vertices(), vf, ef, [](auto, auto, auto, auto) { return true; });
  } catch (const std::invalid_argument&) { thrown = true; }
  assert(thrown);
}

// On a square graph, pulling with the complement of the frontier as candidates matches the plain pull.
void testSquareEquivalence(sycl::queue& q) {
  auto H = sygraph::graph::build::fromIncidence<space::shared>(q, readSmall());
  auto G = sygraph::graph::build::toBipartiteGraph(H);
  const size_t n = G.getVertexCount();
  auto in = sygraph::frontier::makeFrontier<fv::vertex, ft::mlb>(q, G);
  auto cand = sygraph::frontier::makeFrontier<fv::vertex, ft::mlb>(q, G);
  auto plain = sygraph::frontier::makeFrontier<fv::vertex, ft::mlb>(q, G);
  auto with_cand = sygraph::frontier::makeFrontier<fv::vertex, ft::mlb>(q, G);
  for (uint v : {0u, 4u, 8u}) { in.insert(v); }
  for (uint v = 0; v < n; ++v) {
    if (!in.check(v)) { cand.insert(v); }
  }
  advance::frontier<dir::pull, lb::workgroup_mapped, fv::vertex, fv::vertex>(G, in, plain, [](auto, auto, auto, auto) { return true; })
      .waitAndThrow();
  advance::frontier<dir::pull, lb::workgroup_mapped, fv::vertex, fv::vertex>(G, in, cand, with_cand, [](auto, auto, auto, auto) { return true; })
      .waitAndThrow();
  assert(members(plain, n) == members(with_cand, n));
  assert(!members(plain, n).empty());
}

int main() {
  auto q = sygraph::tests::makeQueue();
  testRectangularPull<lb::workgroup_mapped>(q);
  testRectangularPull<lb::bucketing>(q);
  testSquareEquivalence(q);
  return 0;
}
