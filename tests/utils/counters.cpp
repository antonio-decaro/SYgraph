// Built with SYGRAPH_ENABLE_COUNTERS (see tests/CMakeLists.txt): checks that the advance load balancers count the
// vertices, edges and inserts of a launch, and that algorithms label their launches.
#include "test_utils.hpp"

#include <algorithm>
#include <numeric>
#include <vector>

static_assert(sygraph::counters_enabled, "this test must be built with SYGRAPH_ENABLE_COUNTERS");

using sygraph::counter;
using sygraph::Counters;
using sygraph::frontier::frontier_type;
using sygraph::frontier::frontier_view;
using sygraph::operators::load_balancer;
using sygraph::tests::gen::csr_t;
namespace size = sygraph::frontier::size;

uint64_t total(const Counters::Snapshot& s, counter c) { return s.totals[static_cast<size_t>(c)]; }
size_t groups(const Counters::Snapshot& s) { return s.per_group[0].size(); }

// Pushes from the vertices that `pred` selects into an output frontier, accepting the edges to even vertices, and
// checks the counters of the launch against the CSR.
template<load_balancer Lb, frontier_type FT, typename GraphT, typename PredT>
void checkPush(sycl::queue& q, GraphT& graph, const csr_t& csr, PredT pred, const char* op) {
  auto in = sygraph::frontier::makeFrontier<frontier_view::vertex, FT>(q, graph);
  auto out = sygraph::frontier::makeFrontier<frontier_view::vertex, FT>(q, graph);
  sygraph::tests::insertWhere(q, in, pred);

  Counters::clear();
  sygraph::operators::advance::frontier<Lb, frontier_view::vertex, frontier_view::vertex>(
      graph, in, out, [=](auto, auto dst, auto, auto) -> bool { return dst % 2 == 0; }, size::fetch_from_memory);
  Counters::label("push", 7);
  const auto& snaps = Counters::snapshots();
  assert(snaps.size() == 1);
  const auto& s = snaps[0];
  assert(s.label == "push" && s.iteration == 7 && s.op == op);

  const auto& offsets = csr.getRowOffsets();
  const auto& columns = csr.getColumnIndices();
  uint64_t vertices = 0;
  uint64_t edges = 0;
  uint64_t inserts = 0;
  for (size_t u = 0; u < graph.getVertexCount(); ++u) {
    if (!pred(u)) { continue; }
    vertices++;
    edges += offsets[u + 1] - offsets[u];
    for (size_t e = offsets[u]; e < offsets[u + 1]; ++e) { inserts += columns[e] % 2 == 0 ? 1 : 0; }
  }
  assert(total(s, counter::vertices) == vertices);
  assert(total(s, counter::edges) == edges);
  assert(total(s, counter::inserts) == inserts);
  // Every distinct new element costs at least one atomic, and no insert costs more than two.
  assert(total(s, counter::global_atomics) <= 2 * inserts);
  if (inserts > 0) { assert(total(s, counter::global_atomics) > 0); }

  // The summaries agree with the totals.
  for (size_t c = 0; c < static_cast<size_t>(counter::count); ++c) {
    const auto& groups = s.per_group[c];
    assert(std::accumulate(groups.begin(), groups.end(), uint64_t{0}) == s.totals[c]);
    assert(s.item_quantiles[c].size() == Counters::quantile_count);
    assert(s.subgroup_quantiles[c].size() == Counters::quantile_count);
  }
  assert(groups(s) * s.local_size == s.global_size);
}

int main() {
  auto q = sygraph::tests::makeQueue();
  constexpr size_t n = 5000;
  const auto csr = sygraph::tests::gen::randomGraph(n, 4 * n, /*seed=*/29, /*directed=*/true);
  auto graph = sygraph::tests::buildGraph(q, csr, {.directed = true});
  auto pattern = [](size_t v) { return v % 3 == 0; };

  checkPush<load_balancer::workgroup_mapped, frontier_type::mlb>(q, graph, csr, pattern, "advance::workgroup_mapped");
  checkPush<load_balancer::bucketing, frontier_type::mlb>(q, graph, csr, pattern, "advance::bucketing");
  checkPush<load_balancer::workgroup_mapped, frontier_type::sparse>(q, graph, csr, pattern, "advance::workgroup_mapped");
  checkPush<load_balancer::subgroup_mapped, frontier_type::sparse>(q, graph, csr, pattern, "advance::subgroup_mapped");
  checkPush<load_balancer::workitem_mapped, frontier_type::sparse>(q, graph, csr, pattern, "advance::workitem_mapped");

  // A whole-graph advance with no output frontier visits every edge and inserts nothing; unlabelled, it keeps the
  // operator's name.
  Counters::clear();
  sygraph::operators::advance::vertices<load_balancer::workgroup_mapped>(graph, [=](auto, auto, auto, auto) { return true; });
  {
    const auto& s = Counters::snapshots().at(0);
    assert(s.label == "advance::workgroup_mapped" && s.iteration == -1);
    assert(total(s, counter::vertices) == n);
    assert(total(s, counter::edges) == csr.getNumNonzeros());
    assert(total(s, counter::inserts) == 0);
  }

  // A push BFS labels one launch per level, each expanding the vertices of that level once.
  const auto distances = sygraph::tests::ref::bfs(csr, 0);
  Counters::clear();
  sygraph::algorithms::BFS bfs(graph);
  bfs.init(0);
  const auto details = bfs.run(sygraph::algorithms::bfs_direction::push);
  assert(bfs.getDistances() == distances);
  const auto& snaps = Counters::snapshots();
  assert(snaps.size() == details.iterations);
  uint64_t visited = 0;
  for (size_t i = 0; i < snaps.size(); ++i) {
    assert(snaps[i].label == "push" && snaps[i].iteration == static_cast<int64_t>(i) && snaps[i].launch == i);
    visited += total(snaps[i], counter::vertices);
  }
  const auto reached = static_cast<uint64_t>(std::count_if(distances.begin(), distances.end(), [&](uint d) { return d <= n; }));
  assert(visited == reached);

  // JSON output, then release the device buffer while the queue is alive.
  Counters::writeJson("counters_test.json");
  Counters::clear();
  assert(Counters::snapshots().empty());
}
