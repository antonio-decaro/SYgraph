#include "test_utils.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

using frontier_t = sygraph::frontier::Frontier<uint, sygraph::frontier::frontier_type::mlb>;
using sygraph::tests::bitsWhere;
using sygraph::tests::insertWhere;
using sygraph::tests::readBits;

// Reads the vertex list, sorted.
std::vector<uint> readVertexList(sycl::queue& q, const frontier_t& f) {
  const auto& list = f.getDeviceFrontier().getVertexList();
  uint32_t count = 0;
  q.copy(list.getCount(), &count, 1).wait();
  assert(count <= list.getCapacity());
  std::vector<uint> items(count);
  if (count > 0) { q.copy(list.getItems(), items.data(), count).wait(); }
  std::sort(items.begin(), items.end());
  return items;
}

std::vector<uint> elementsOf(const std::vector<bool>& bits) {
  std::vector<uint> elements;
  for (size_t i = 0; i < bits.size(); ++i) {
    if (bits[i]) { elements.push_back(static_cast<uint>(i)); }
  }
  return elements;
}

// Every level of the bitmap is zero.
void expectAllLevelsEmpty(frontier_t& f) {
  auto state = f.saveState();
  for (const auto& level : state.data) {
    assert(std::all_of(level.begin(), level.end(), [](auto word) { return word == 0; }));
  }
}

// tryInsert() reports whether the element is new.
void testInsertResult(sycl::queue& q) {
  frontier_t f{q, 100};
  auto bitmap = f.getDeviceFrontier();
  int* results = sycl::malloc_shared<int>(3, q);
  q.single_task([=]() {
     results[0] = bitmap.tryInsert(42);
     results[1] = bitmap.tryInsert(42);
     results[2] = bitmap.tryInsert(43);
   }).wait();
  assert(results[0] == 1 && results[1] == 0 && results[2] == 1);
  sycl::free(results, q);
}

template<typename PredT>
void testPattern(sycl::queue& q, size_t n, PredT pattern) {
  const size_t range = sygraph::types::detail::byte_size * sizeof(sygraph::types::bitmap_type_t);
  {
    const auto bits = bitsWhere(n, pattern);
    const auto elements = elementsOf(bits);

    // Built from the bitmap, without tracking.
    frontier_t built{q, n};
    insertWhere(q, built, [=](size_t i) { return i % 37 == 0 || i == n - 1; });
    built.clear();
    insertWhere(q, built, pattern);
    assert(!built.isVertexListCurrent());
    bool threw = false;
    try {
      (void)built.listedCount();
    } catch (const std::logic_error&) { threw = true; }
    assert(threw);
    built.buildVertexList().wait();
    assert(readVertexList(q, built) == elements);

    // Tracked while inserting, including duplicate inserts.
    frontier_t tracked{q, n};
    tracked.setTracking(true);
    tracked.clear();
    assert(tracked.isVertexListCurrent());
    insertWhere(q, tracked, pattern);
    insertWhere(q, tracked, pattern);
    assert(readVertexList(q, tracked) == elements);
    assert(readBits(q, tracked) == bits);
    assert(tracked.listedCount() == elements.size());

    // prepareVertexList() keeps a current list as it is.
    tracked.prepareVertexList().wait();
    assert(readVertexList(q, tracked) == elements);

    // Sparse (or, for the dense pattern, full) clear leaves every level and the list empty.
    tracked.clearAsync().wait();
    expectAllLevelsEmpty(tracked);
    assert(readVertexList(q, tracked).empty());
    assert(tracked.empty());
    assert(tracked.listedCount() == 0);

    // The frontier is usable again after the clear.
    insertWhere(q, tracked, pattern);
    assert(readVertexList(q, tracked) == elements);
    tracked.computeActiveFrontier().wait();
    assert(sygraph::tests::activeOffsets(q, tracked) == sygraph::tests::expectedWords(bits, range));

    // merge() makes the list stale; prepareVertexList() rebuilds it.
    frontier_t other{q, n};
    insertWhere(q, other, [](size_t i) { return i % 5 == 0; });
    tracked.merge(other);
    assert(!tracked.isVertexListCurrent());
    tracked.prepareVertexList().wait();
    assert(tracked.isVertexListCurrent());
    assert(readVertexList(q, tracked) == elementsOf(bitsWhere(n, [&](size_t i) { return pattern(i) || i % 5 == 0; })));

    // swap() carries the list and its state.
    frontier_t empty{q, n};
    empty.setTracking(true);
    empty.clear();
    sygraph::frontier::swap(tracked, empty);
    assert(tracked.isVertexListCurrent() && empty.isVertexListCurrent());
    assert(readVertexList(q, tracked).empty());
    tracked.clear();
    empty.clear();
    expectAllLevelsEmpty(empty);
  }
}

void testSize(sycl::queue& q, size_t n) {
  const size_t range = sygraph::types::detail::byte_size * sizeof(sygraph::types::bitmap_type_t);
  // Sparse: the sparse clear path. Dense: more listed elements than words, so the clear falls back to a full reset.
  testPattern(q, n, [=](size_t i) { return i % 37 == 0 || i == n - 1; });
  testPattern(q, n, [=](size_t i) { return i % 3 != 0 || i < range; });
}

int main() {
  auto q = sygraph::tests::makeQueue();
  testInsertResult(q);
  for (size_t n : {1, 31, 32, 33, 1000, 4097, 100000}) { testSize(q, n); }
}
