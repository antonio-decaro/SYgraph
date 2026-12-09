#include "hypergraph_fixtures.hpp"
#include "test_utils.hpp"

#include <utility>
#include <vector>

using namespace sygraph::tests::hyper;
using space = sygraph::memory::space;

static_assert(sygraph::graph::detail::TraversableConcept<sygraph::graph::detail::SideView<uint, uint, float>>);

int main() {
  auto q = sygraph::tests::makeQueue();

  auto H = sygraph::graph::build::fromIncidence<space::shared>(q, readSmall());
  using H_t = decltype(H);
  static_assert(std::is_same_v<H_t::vertex_t, H_t::hyperedge_t>);
  static_assert(std::is_base_of_v<sygraph::graph::Hypergraph<H_t::vertex_t, H_t::edge_t, H_t::weight_t>, H_t>);

  // The host queries answer the same through the public interface.
  const sygraph::graph::Hypergraph<H_t::vertex_t, H_t::edge_t, H_t::weight_t>& base = H;
  assert(base.getVertexCount() == 6 && base.getHyperedgeCount() == 4 && base.getPinCount() == 10);
  assert(base.getDegree(1) == 2 && base.getCardinality(0) == 3);
  assert(!base.getProperties().weighted_hyperedges);

  // Counts, degrees and cardinalities.
  assert(H.getVertexCount() == 6);
  assert(H.getHyperedgeCount() == 4);
  assert(H.getPinCount() == 10);
  const std::vector<size_t> degrees{1, 2, 2, 2, 1, 2};
  const std::vector<size_t> cardinalities{3, 2, 3, 2};
  for (uint v = 0; v < 6; ++v) { assert(H.getDegree(v) == degrees[v]); }
  for (uint e = 0; e < 4; ++e) { assert(H.getCardinality(e) == cardinalities[e]); }
  assert(H.getHyperedgeWeights() == nullptr);

  // The CSC is the transpose of the CSR, sorted.
  assert(H.getTransposedIncidence().getRowOffsets() == small_t_offsets);
  assert(H.getTransposedIncidence().getColumnIndices() == small_t_columns);

  // Side views: each reports its own rows and the other side as destinations.
  auto& V = H.vertices();
  auto& E = H.hyperedges();
  assert(V.getVertexCount() == 6 && V.getDestinationCount() == 4 && V.getEdgeCount() == 10);
  assert(E.getVertexCount() == 4 && E.getDestinationCount() == 6 && E.getEdgeCount() == 10);
  assert(V.getInverseDeviceGraph()._row_offsets == E.getDeviceGraph()._row_offsets);

  // Device views work inside a kernel.
  uint* card = sycl::malloc_shared<uint>(4, q);
  uint* deg = sycl::malloc_shared<uint>(6, q);
  {
    auto ev = E.getDeviceGraph();
    auto vv = V.getDeviceGraph();
    q.parallel_for(sycl::range<1>{6}, [=](sycl::id<1> i) {
       deg[i] = static_cast<uint>(vv.getDegree(i[0]));
       if (i[0] < 4) { card[i] = static_cast<uint>(ev.getDegree(i[0])); }
     }).wait();
  }
  for (uint v = 0; v < 6; ++v) { assert(deg[v] == degrees[v]); }
  for (uint e = 0; e < 4; ++e) { assert(card[e] == cardinalities[e]); }
  sycl::free(card, q);
  sycl::free(deg, q);

  // Moving keeps the views valid.
  auto H2 = std::move(H);
  assert(H2.vertices().getVertexCount() == 6);
  assert(H2.hyperedges().getDeviceGraph().getDestinationVertex(0) == 0);

  // Hyperedge weights reach the device.
  {
    std::istringstream iss("2 3 1\n5 1 2\n7 2 3\n");
    auto W = sygraph::graph::build::fromIncidence<space::shared>(q, sygraph::io::incidence::fromHgr<float, uint, uint>(iss));
    assert(W.getProperties().weighted_hyperedges);
    assert(W.getHyperedgeWeights()[0] == 5.f && W.getHyperedgeWeights()[1] == 7.f);
  }

  // A pin pointing past the declared hyperedges is rejected.
  {
    sygraph::formats::Incidence<float, uint, uint> bad;
    bad.pins = sygraph::formats::CSR<float, uint, uint>({0, 1}, {3}, {1.f});
    bad.n_hyperedges = 2;
    bool thrown = false;
    try {
      auto B = sygraph::graph::build::fromIncidence<space::shared>(q, std::move(bad));
    } catch (const std::out_of_range&) { thrown = true; }
    assert(thrown);
  }

  // Device memory space builds too.
  auto D = sygraph::graph::build::fromIncidence<space::device>(q, readSmall());
  assert(D.getCardinality(2) == 3);

  return 0;
}
