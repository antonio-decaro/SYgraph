#include "test_utils.hpp"

#include <algorithm>
#include <vector>

using sygraph::frontier::frontier_type;
using sygraph::tests::bitsWhere;
using sygraph::tests::insertWhere;
using sygraph::tests::readBits;

using frontier_t = sygraph::frontier::Frontier<uint32_t, frontier_type::sparse>;

std::vector<uint32_t> readList(sycl::queue& q, const frontier_t& frontier) {
  std::vector<uint32_t> listed(frontier.size());
  if (!listed.empty()) { q.copy(frontier.getDeviceFrontier().getVertexList().getItems(), listed.data(), listed.size()).wait(); }
  std::sort(listed.begin(), listed.end());
  return listed;
}

std::vector<uint32_t> elementsOf(const std::vector<bool>& bits) {
  std::vector<uint32_t> elements;
  for (size_t i = 0; i < bits.size(); ++i) {
    if (bits[i]) { elements.push_back(static_cast<uint32_t>(i)); }
  }
  return elements;
}

// insert() returns true only for the call that adds the element, also when work-items race on the same element.
void testInsertResult(sycl::queue& q) {
  frontier_t frontier{q, 100};
  uint32_t* added = sycl::malloc_shared<uint32_t>(1, q);
  *added = 0;
  auto dev = frontier.getDeviceFrontier();
  q.parallel_for(sycl::range<1>{1024}, [=](sycl::id<1> i) {
     if (dev.insert(static_cast<uint32_t>(i[0] % 10))) {
       sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(*added);
       ref.fetch_add(1U);
     }
   }).wait();
  assert(*added == 10);
  assert(frontier.size() == 10);
  assert(frontier.check(3) && !frontier.check(10));
  sycl::free(added, q);
}

template<typename PredT>
void testPattern(sycl::queue& q, size_t n, PredT pattern) {
  const auto bits = bitsWhere(n, pattern);
  const auto elements = elementsOf(bits);

  frontier_t frontier{q, n};
  assert(frontier.empty());

  // Duplicate inserts are listed once.
  insertWhere(q, frontier, pattern);
  insertWhere(q, frontier, pattern);
  assert(readBits(q, frontier) == bits);
  assert(readList(q, frontier) == elements);
  assert(frontier.size() == elements.size());
  assert(frontier.empty() == elements.empty());

  // The clear (sparse, or full for dense patterns) leaves the bitmap and the list empty, and the frontier reusable.
  frontier.clear();
  assert(frontier.empty());
  assert(readBits(q, frontier) == std::vector<bool>(n, false));
  insertWhere(q, frontier, pattern);
  assert(readList(q, frontier) == elements);

  // swap() exchanges the contents.
  frontier_t other{q, n};
  sygraph::frontier::swap(frontier, other);
  assert(frontier.empty());
  assert(readList(q, other) == elements);
  assert(readBits(q, other) == bits);
}

int main() {
  auto q = sygraph::tests::makeQueue();
  testInsertResult(q);
  for (size_t n : {1, 31, 32, 33, 1000, 4097, 100000}) {
    testPattern(q, n, [=](size_t i) { return i % 37 == 0 || i == n - 1; }); // sparse clear
    testPattern(q, n, [=](size_t i) { return i % 3 != 0; });               // more elements than words: full clear
  }
}
