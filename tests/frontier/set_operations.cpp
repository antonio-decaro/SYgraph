#include "test_utils.hpp"

#include <sygraph/frontier/set_operations.hpp>

#include <vector>

#pragma clang diagnostic ignored "-Wdeprecated-declarations" // the bitmap frontier is deprecated but still supported

using sygraph::frontier::frontier_type;
using sygraph::tests::bitsWhere;
using sygraph::tests::insertWhere;
using sygraph::tests::readBits;

template<frontier_type Type>
using frontier_t = sygraph::frontier::Frontier<uint32_t, Type>;

// Builds a `Type` frontier holding the elements for which `pred` is true.
template<frontier_type Type, typename PredT>
frontier_t<Type> makeWith(sycl::queue& q, size_t n, PredT pred) {
  frontier_t<Type> frontier{q, n};
  insertWhere(q, frontier, pred);
  return frontier;
}

// merge, intersect and subtract of a `SrcType` frontier into a `DstType` one, against the expected sets.
template<frontier_type SrcType, frontier_type DstType>
void testPair(sycl::queue& q, size_t n) {
  auto in_src = [=](size_t i) { return i % 7 == 0 || i == n - 1; };
  auto in_dst = [](size_t i) { return i % 3 == 0; };
  const auto src = makeWith<SrcType>(q, n, in_src);

  {
    auto dst = makeWith<DstType>(q, n, in_dst);
    sygraph::frontier::merge(dst, src).waitAndThrow();
    assert(readBits(q, dst) == bitsWhere(n, [=](size_t i) { return in_src(i) || in_dst(i); }));
    if constexpr (DstType == frontier_type::sparse) {
      // A sparse destination lists every element once.
      size_t expected = 0;
      for (size_t i = 0; i < n; ++i) { expected += (in_src(i) || in_dst(i)) ? 1 : 0; }
      assert(dst.size() == expected);
    }
  }
  if constexpr (DstType != frontier_type::sparse) {
    auto dst = makeWith<DstType>(q, n, in_dst);
    sygraph::frontier::intersect(dst, src).waitAndThrow();
    assert(readBits(q, dst) == bitsWhere(n, [=](size_t i) { return in_src(i) && in_dst(i); }));

    auto dst2 = makeWith<DstType>(q, n, in_dst);
    sygraph::frontier::subtract(dst2, src).waitAndThrow();
    assert(readBits(q, dst2) == bitsWhere(n, [=](size_t i) { return in_dst(i) && !in_src(i); }));
  }
  assert(readBits(q, src) == bitsWhere(n, in_src)); // the source is never modified
}

int main() {
  auto q = sygraph::tests::makeQueue();
  for (size_t n : {1, 33, 1000, 100000}) {
    testPair<frontier_type::mlb, frontier_type::mlb>(q, n);
    testPair<frontier_type::bitmap, frontier_type::bitmap>(q, n);
    testPair<frontier_type::sparse, frontier_type::sparse>(q, n);
    testPair<frontier_type::sparse, frontier_type::mlb>(q, n);
    testPair<frontier_type::mlb, frontier_type::sparse>(q, n);
    testPair<frontier_type::sparse, frontier_type::bitmap>(q, n);
    testPair<frontier_type::bitmap, frontier_type::sparse>(q, n);
    testPair<frontier_type::mlb, frontier_type::bitmap>(q, n);
  }
}
