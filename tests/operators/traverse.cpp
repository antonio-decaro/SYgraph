#include "test_utils.hpp"

#include <algorithm>
#include <vector>

using sygraph::frontier::frontier_type;
using sygraph::frontier::frontier_view;
using sygraph::operators::load_balancer;
using sygraph::operators::advance::TraverseOptions;
using sygraph::tests::gen::csr_t;

// Runs a BFS with traverse() and checks the distances and the level count against the CPU reference.
template<load_balancer Lb, typename GraphT>
void expectBFS(sycl::queue& q, GraphT& graph, const csr_t& csr, uint source, TraverseOptions options) {
  const size_t n = graph.getVertexCount();
  const auto expected = sygraph::tests::ref::bfs(csr, source);
  const uint unreached = static_cast<uint>(n + 1);

  uint* dist = sycl::malloc_shared<uint>(n, q);
  q.fill(dist, unreached, n).wait();
  dist[source] = 0;

  auto frontier = sygraph::frontier::makeFrontier<frontier_view::vertex, frontier_type::mlb>(q, graph);
  frontier.insert(source);
  const auto result = sygraph::operators::advance::traverse<Lb>(
      graph,
      frontier,
      [=](auto, auto dst, auto, auto, auto ctx) -> bool {
        if (dist[dst] != unreached) { return false; }
        dist[dst] = ctx.level() + 1;
        return true;
      },
      options);

  std::vector<uint> actual(dist, dist + n);
  sycl::free(dist, q);

  if (options.max_levels == std::numeric_limits<size_t>::max()) {
    assert(actual == expected);
    uint deepest = 0;
    for (uint d : expected) {
      if (d != unreached) { deepest = std::max(deepest, d); }
    }
    assert(result.levels == deepest + 1);
    assert(frontier.empty());
  } else {
    // Stopped early: exactly the vertices within max_levels hops are reached.
    assert(result.levels <= options.max_levels);
    for (size_t v = 0; v < n; ++v) {
      if (expected[v] <= options.max_levels) {
        assert(actual[v] == expected[v]);
      } else {
        assert(actual[v] == unreached);
      }
    }
  }
  assert(result.fused_levels + result.dense_levels <= result.levels);
  assert(options.fused || result.fused_levels == 0);
}

// A functor without the context argument also works.
template<typename GraphT>
void expectReachability(sycl::queue& q, GraphT& graph, const csr_t& csr, uint source) {
  const size_t n = graph.getVertexCount();
  const auto expected = sygraph::tests::ref::bfs(csr, source);
  uint* seen = sycl::malloc_shared<uint>(n, q);
  q.fill(seen, 0U, n).wait();
  seen[source] = 1;

  auto frontier = sygraph::frontier::makeFrontier<frontier_view::vertex, frontier_type::mlb>(q, graph);
  frontier.insert(source);
  sygraph::operators::advance::traverse(graph, frontier, [=](auto, auto dst, auto, auto) -> bool {
    uint expected_flag = 0;
    return sygraph::sync::cas(seen + dst, expected_flag, 1U);
  });

  for (size_t v = 0; v < n; ++v) { assert((seen[v] == 1) == (expected[v] != n + 1)); }
  sycl::free(seen, q);
}

template<load_balancer Lb, typename GraphT>
void runOptions(sycl::queue& q, GraphT& graph, const csr_t& csr, uint source) {
  for (size_t check_every : {1, 3, 16}) {
    expectBFS<Lb>(q, graph, csr, source, {.check_every = check_every, .fused = false});
    expectBFS<Lb>(q, graph, csr, source, {.check_every = check_every, .fused = true});
  }
  // A tiny fused threshold switches between fused and multi-work-group levels often.
  expectBFS<Lb>(q, graph, csr, source, {.check_every = 2, .fused = true, .fused_threshold = 3});
  expectBFS<Lb>(q, graph, csr, source, {.check_every = 2, .fused = true, .fused_threshold = 1});
  // Dense mode on every level above a handful of vertices, alone and mixed with fused mode.
  expectBFS<Lb>(q, graph, csr, source, {.check_every = 3, .fused = false, .dense_threshold = 8});
  expectBFS<Lb>(q, graph, csr, source, {.check_every = 3, .fused = true, .fused_threshold = 4, .dense_threshold = 16});
  // Early stop, in both modes.
  expectBFS<Lb>(q, graph, csr, source, {.check_every = 4, .max_levels = 5, .fused = false});
  expectBFS<Lb>(q, graph, csr, source, {.check_every = 4, .max_levels = 5, .fused = true});
}

template<typename GraphT>
void runGraph(sycl::queue& q, GraphT& graph, const csr_t& csr, std::initializer_list<uint> sources) {
  for (uint source : sources) {
    runOptions<load_balancer::workgroup_mapped>(q, graph, csr, source);
    runOptions<load_balancer::subgroup_mapped>(q, graph, csr, source);
    runOptions<load_balancer::workitem_mapped>(q, graph, csr, source);
    runOptions<load_balancer::automatic>(q, graph, csr, source);
    runOptions<load_balancer::bucketing>(q, graph, csr, source);
    expectReachability(q, graph, csr, source);
  }
}

int main() {
  auto q = sygraph::tests::makeQueue();
  sycl::queue in_order_q{q.get_device(), sycl::property::queue::in_order{}};

  for (sycl::queue* queue : {&q, &in_order_q}) {
    // Road-like: a grid and a long path (thousands of levels).
    const auto grid = sygraph::tests::gen::gridGraph(120, 80);
    auto grid_graph = sygraph::tests::buildGraph(*queue, grid);
    runGraph(*queue, grid_graph, grid, {0, 120 * 40 + 60});

    const auto path = sygraph::tests::gen::gridGraph(3000, 1);
    auto path_graph = sygraph::tests::buildGraph(*queue, path);
    runGraph(*queue, path_graph, path, {0, 1500});

    // Random graphs: wide frontiers, unreachable vertices, directed edges.
    const auto random = sygraph::tests::gen::randomGraph(10000, 30000, /*seed=*/5, /*directed=*/false);
    auto random_graph = sygraph::tests::buildGraph(*queue, random);
    runGraph(*queue, random_graph, random, {0});

    const auto directed = sygraph::tests::gen::randomGraph(10000, 30000, /*seed=*/9, /*directed=*/true);
    auto directed_graph = sygraph::tests::buildGraph(*queue, directed, {.directed = true});
    runGraph(*queue, directed_graph, directed, {3});
  }
}
