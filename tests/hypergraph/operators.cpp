#include "fixtures.hpp"
#include "test_utils.hpp"

#include <vector>

using namespace sygraph::tests::hyper;
using space = sygraph::memory::space;
using lb_t = sygraph::operators::load_balancer;
using fv_t = sygraph::frontier::frontier_view;
using ft_t = sygraph::frontier::frontier_type;
namespace advance = sygraph::operators::advance;

constexpr uint unset = 0xFFFFFFFFu;

// Hypergraph BFS written only with existing operators on the two side views: one push advance from vertices to
// hyperedges, one from hyperedges to vertices, per level.
template<lb_t Lb, ft_t FT, typename HypergraphT>
void hyperBfs(HypergraphT& H, uint source, std::vector<uint>& vlevel, std::vector<uint>& elevel) {
  auto& q = H.getQueue();
  auto& V = H.vertices();
  auto& E = H.hyperedges();
  const size_t n = H.getVertexCount();
  const size_t m = H.getHyperedgeCount();

  auto vin = sygraph::frontier::makeFrontier<fv_t::vertex, FT>(q, V);
  auto vout = sygraph::frontier::makeFrontier<fv_t::vertex, FT>(q, V);
  auto ef = sygraph::frontier::makeFrontier<fv_t::vertex, FT>(q, E);

  uint* vl = sycl::malloc_shared<uint>(n, q);
  uint* el = sycl::malloc_shared<uint>(m, q);
  q.fill(vl, unset, n).wait();
  q.fill(el, unset, m).wait();
  vl[source] = 0;
  vin.insert(source);

  uint level = 0;
  while (!vin.empty()) {
    advance::frontier<Lb, fv_t::vertex, fv_t::vertex>(V, vin, ef, [=](auto v, auto e, auto, auto) -> bool {
      sycl::atomic_ref<uint, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(el[e]);
      uint expected = unset;
      return ref.compare_exchange_strong(expected, level);
    }).waitAndThrow();
    advance::frontier<Lb, fv_t::vertex, fv_t::vertex>(E, ef, vout, [=](auto e, auto v, auto, auto) -> bool {
      sycl::atomic_ref<uint, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(vl[v]);
      uint expected = unset;
      return ref.compare_exchange_strong(expected, level + 1);
    }).waitAndThrow();
    ef.clear();
    sygraph::frontier::swap(vin, vout);
    vout.clear();
    ++level;
  }

  vlevel.assign(vl, vl + n);
  elevel.assign(el, el + m);
  sycl::free(vl, q);
  sycl::free(el, q);
}

template<lb_t Lb, ft_t FT, typename HypergraphT>
void checkSmall(HypergraphT& H) {
  std::vector<uint> vl, el;
  hyperBfs<Lb, FT>(H, 0, vl, el);
  assert(vl == small_vertex_levels);
  assert(el == small_hyperedge_levels);
}

int main() {
  auto q = sygraph::tests::makeQueue();
  auto H = sygraph::hypergraph::build::fromIncidence<space::shared>(q, readSmall());

  // Frontiers sized by the side they are built from.
  {
    auto vf = sygraph::frontier::makeFrontier<fv_t::vertex, ft_t::mlb>(q, H.vertices());
    auto ef = sygraph::frontier::makeFrontier<fv_t::vertex, ft_t::mlb>(q, H.hyperedges());
    assert(vf.getNumElems() == 6);
    assert(ef.getNumElems() == 4);
  }

  // Push advance in both directions, with the workgroup_mapped and bucketing load balancers. (workitem_mapped is not
  // reachable through advance::frontier on develop: its dispatch does not compile for any graph type.)
  checkSmall<lb_t::workgroup_mapped, ft_t::mlb>(H);
  checkSmall<lb_t::bucketing, ft_t::mlb>(H);
  checkSmall<lb_t::workgroup_mapped, ft_t::bitmap>(H);
  checkSmall<lb_t::bucketing, ft_t::bitmap>(H);

  // A hyperedge larger than a work-group: vertex 0 and 3000 more vertices in e0, then a chain e1 = {3000, 3001}.
  {
    const uint big = 3000;
    std::vector<std::tuple<uint, uint, float>> pins;
    for (uint v = 0; v <= big; ++v) { pins.emplace_back(v, 0, 1.f); }
    pins.emplace_back(big, 1, 1.f);
    pins.emplace_back(big + 1, 1, 1.f);
    auto B = sygraph::hypergraph::build::fromIncidence<space::shared>(q, sygraph::hypergraph::fromPins<float, uint, uint>(big + 2, 2, pins));
    std::vector<uint> vl, el;
    hyperBfs<lb_t::workgroup_mapped, ft_t::mlb>(B, 0, vl, el);
    for (uint v = 1; v <= big; ++v) { assert(vl[v] == 1); }
    assert(vl[big + 1] == 2);
    hyperBfs<lb_t::bucketing, ft_t::mlb>(B, 0, vl, el);
    for (uint v = 1; v <= big; ++v) { assert(vl[v] == 1); }
    assert(vl[big + 1] == 2);
  }

  // filter and for on the hyperedge side.
  {
    auto& E = H.hyperedges();
    auto all = sygraph::frontier::makeFrontier<fv_t::vertex, ft_t::mlb>(q, E);
    auto big = sygraph::frontier::makeFrontier<fv_t::vertex, ft_t::mlb>(q, E);
    for (uint e = 0; e < 4; ++e) { all.insert(e); }
    auto ev = E.getDeviceGraph();
    sygraph::operators::filter::external(E, all, big, [=](auto e) { return ev.getDegree(e) == 3; }).waitAndThrow();
    assert(big.check(0) && big.check(2) && !big.check(1) && !big.check(3));

    uint* seen = sycl::malloc_shared<uint>(4, q);
    q.fill(seen, 0u, 4).wait();
    sygraph::operators::compute::execute<fv_t::vertex>(E, big, [=](auto e) { seen[e] = 1; }).waitAndThrow();
    assert(seen[0] == 1 && seen[1] == 0 && seen[2] == 1 && seen[3] == 0);
    sycl::free(seen, q);
  }

  // Merge intersection on the hyperedge side counts shared vertices; on the vertex side, shared hyperedges.
  {
    uint* out = sycl::malloc_shared<uint>(2, q);
    auto ev = H.hyperedges().getDeviceGraph();
    auto vv = H.vertices().getDeviceGraph();
    q.single_task([=] {
       out[0] = static_cast<uint>(ev.getIntersectionCount(2u, 3u, [](auto) {}));
       out[1] = static_cast<uint>(vv.getIntersectionCount(1u, 2u, [](auto) {}));
     }).wait();
    assert(out[0] == 1); // e2 = {3, 4, 5}, e3 = {1, 5}
    assert(out[1] == 1); // v1 in {e0, e3}, v2 in {e0, e1}
    sycl::free(out, q);
  }

  return 0;
}
