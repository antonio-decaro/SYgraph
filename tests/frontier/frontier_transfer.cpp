#include "test_utils.hpp"

#include <sygraph/frontier/transfer.hpp>

#include <vector>

#pragma clang diagnostic ignored "-Wdeprecated-declarations" // the bitmap frontier is deprecated but still supported

using sygraph::frontier::frontier_type;
using sygraph::tests::bitsWhere;
using sygraph::tests::insertWhere;
using sygraph::tests::readBits;

// merge then removeAll from a `SrcType` frontier into a `DstType` one, against the expected sets.
template<frontier_type SrcType, frontier_type DstType>
void testPair(sycl::queue& q, size_t n) {
  auto src_pattern = [=](size_t i) { return i % 7 == 0 || i == n - 1; };
  auto dst_pattern = [](size_t i) { return i % 3 == 0; };

  sygraph::frontier::Frontier<uint32_t, SrcType> src{q, n};
  sygraph::frontier::Frontier<uint32_t, DstType> dst{q, n};
  insertWhere(q, src, src_pattern);
  insertWhere(q, dst, dst_pattern);

  sygraph::frontier::merge(q, dst, src).waitAndThrow();
  assert(readBits(q, dst) == bitsWhere(n, [=](size_t i) { return src_pattern(i) || dst_pattern(i); }));
  assert(readBits(q, src) == bitsWhere(n, src_pattern)); // the source is not modified

  if constexpr (DstType == frontier_type::sparse) {
    // A sparse destination lists every element once.
    size_t expected = 0;
    for (size_t i = 0; i < n; ++i) { expected += (src_pattern(i) || dst_pattern(i)) ? 1 : 0; }
    assert(dst.size() == expected);
  } else {
    sygraph::frontier::removeAll(q, dst, src).waitAndThrow();
    assert(readBits(q, dst) == bitsWhere(n, [=](size_t i) { return dst_pattern(i) && !src_pattern(i); }));
  }
}

int main() {
  auto q = sygraph::tests::makeQueue();
  for (size_t n : {1, 33, 1000, 100000}) {
    testPair<frontier_type::sparse, frontier_type::mlb>(q, n);
    testPair<frontier_type::mlb, frontier_type::sparse>(q, n);
    testPair<frontier_type::mlb, frontier_type::mlb>(q, n);
    testPair<frontier_type::sparse, frontier_type::sparse>(q, n);
    testPair<frontier_type::bitmap, frontier_type::sparse>(q, n);
    testPair<frontier_type::sparse, frontier_type::bitmap>(q, n);
    testPair<frontier_type::bitmap, frontier_type::bitmap>(q, n);
  }
}
