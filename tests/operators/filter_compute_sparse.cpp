#include "test_utils.hpp"

#include <algorithm>
#include <limits>
#include <vector>

using sygraph::frontier::frontier_type;
using sygraph::frontier::frontier_view;
using sygraph::tests::bitsWhere;
using sygraph::tests::insertWhere;
using sygraph::tests::readBits;
namespace compute = sygraph::operators::compute;
namespace filter = sygraph::operators::filter;

// Runs compute::execute and returns how many times each vertex was visited.
template<typename GraphT, typename FrontierT>
std::vector<uint32_t> executeCounts(sycl::queue& q, GraphT& graph, const FrontierT& frontier) {
  const size_t n = graph.getVertexCount();
  uint32_t* counts = sycl::malloc_shared<uint32_t>(n, q);
  q.fill(counts, 0U, n).wait();
  compute::execute<frontier_view::vertex>(graph, frontier, [=](auto v) { sygraph::sync::atomicFetchAdd(counts + v, 1U); }).waitAndThrow();
  std::vector<uint32_t> result(counts, counts + n);
  sycl::free(counts, q);
  return result;
}

void expectVisitedOnce(const std::vector<uint32_t>& counts, const std::vector<bool>& expected) {
  for (size_t v = 0; v < counts.size(); ++v) { assert(counts[v] == (expected[v] ? 1U : 0U)); }
}

// A sparse frontier lists each element of its bitmap exactly once.
template<typename FrontierT>
void expectListed(sycl::queue& q, const FrontierT& frontier) {
  if constexpr (requires { frontier.getDeviceFrontier().getVertexList(); }) {
    const auto bits = readBits(q, frontier);
    assert(frontier.size() == static_cast<size_t>(std::count(bits.begin(), bits.end(), true)));
  }
}

// external and split read and write any pair of frontier types.
template<frontier_type InType, frontier_type TrueType, frontier_type FalseType, typename GraphT>
void testFilters(sycl::queue& q, GraphT& graph) {
  const size_t n = graph.getVertexCount();
  auto pattern = [](size_t v) { return (v * 2654435761u) % 3 == 0 || v == 0 || v == 10000 - 1; };
  auto even = [](size_t v) { return v % 2 == 0; };
  auto stale = [](size_t v) { return v % 5 == 0; };

  auto in = sygraph::frontier::makeFrontier<frontier_view::vertex, InType>(q, graph);
  auto out_true = sygraph::frontier::makeFrontier<frontier_view::vertex, TrueType>(q, graph);
  auto out_false = sygraph::frontier::makeFrontier<frontier_view::vertex, FalseType>(q, graph);
  insertWhere(q, in, pattern);
  const auto in_bits = readBits(q, in);
  assert(in_bits == bitsWhere(n, pattern));

  // external keeps the elements for which the predicate is true; stale output content is cleared.
  insertWhere(q, out_true, stale);
  filter::external(graph, in, out_true, [](auto v) { return v % 2 == 0; }).waitAndThrow();
  assert(readBits(q, out_true) == bitsWhere(n, [=](size_t v) { return pattern(v) && even(v); }));
  assert(readBits(q, in) == in_bits);

  // split sends each element to exactly one output; both outputs are cleared first.
  insertWhere(q, out_true, stale);
  insertWhere(q, out_false, stale);
  filter::split(graph, in, out_true, out_false, [](auto v) { return v % 2 == 0; }).waitAndThrow();
  assert(readBits(q, out_true) == bitsWhere(n, [=](size_t v) { return pattern(v) && even(v); }));
  assert(readBits(q, out_false) == bitsWhere(n, [=](size_t v) { return pattern(v) && !even(v); }));
  assert(readBits(q, in) == in_bits);
  // A sparse output lists each of its elements once.
  expectListed(q, out_true);
  expectListed(q, out_false);

  // split of an empty input leaves both outputs empty.
  auto empty = sygraph::frontier::makeFrontier<frontier_view::vertex, InType>(q, graph);
  insertWhere(q, out_true, stale);
  insertWhere(q, out_false, stale);
  filter::split(graph, empty, out_true, out_false, [](auto) { return true; }).waitAndThrow();
  assert(out_true.empty());
  assert(out_false.empty());
}

int main() {
  auto q = sygraph::tests::makeQueue();
  constexpr size_t n = 10000;
  const auto csr = sygraph::tests::gen::randomGraph(n, 4 * n, /*seed=*/29, /*directed=*/false);
  auto graph = sygraph::tests::buildGraph(q, csr);

  testFilters<frontier_type::sparse, frontier_type::sparse, frontier_type::sparse>(q, graph);
  testFilters<frontier_type::sparse, frontier_type::mlb, frontier_type::sparse>(q, graph);
  testFilters<frontier_type::mlb, frontier_type::sparse, frontier_type::mlb>(q, graph);
  testFilters<frontier_type::mlb, frontier_type::mlb, frontier_type::mlb>(q, graph);

  auto pattern = [](size_t v) { return (v * 2654435761u) % 7 == 0 || v == n - 1; };
  auto f = sygraph::frontier::makeFrontier<frontier_view::vertex, frontier_type::sparse>(q, graph);
  insertWhere(q, f, pattern);

  // execute visits every listed vertex exactly once.
  expectVisitedOnce(executeCounts(q, graph, f), bitsWhere(n, pattern));

  // reduce over a sparse frontier; the accumulator's initial value takes part in the reduction.
  uint64_t expected_sum = 7;
  uint32_t expected_min = std::numeric_limits<uint32_t>::max();
  for (size_t v = 0; v < n; ++v) {
    if (!pattern(v)) { continue; }
    expected_sum += v;
    expected_min = std::min<uint32_t>(expected_min, v);
  }
  uint64_t sum = 7;
  compute::reduce<frontier_view::vertex, sycl::plus<uint64_t>>(graph, f, sum, [](auto v, auto& acc) { acc += static_cast<uint64_t>(v); }).waitAndThrow();
  assert(sum == expected_sum);
  uint32_t min = std::numeric_limits<uint32_t>::max();
  compute::reduce<frontier_view::vertex, sycl::minimum<uint32_t>>(graph, f, min, [](auto v, auto& acc) { acc.combine(v); }).waitAndThrow();
  assert(min == expected_min);

  // An empty sparse frontier: no visits, accumulator unchanged.
  auto empty = sygraph::frontier::makeFrontier<frontier_view::vertex, frontier_type::sparse>(q, graph);
  expectVisitedOnce(executeCounts(q, graph, empty), std::vector<bool>(n, false));
  uint64_t untouched = 42;
  compute::reduce<frontier_view::vertex, sycl::plus<uint64_t>>(graph, empty, untouched, [](auto v, auto& acc) { acc += static_cast<uint64_t>(v); }).waitAndThrow();
  assert(untouched == 42);
}
