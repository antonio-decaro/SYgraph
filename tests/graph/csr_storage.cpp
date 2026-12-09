#include "test_utils.hpp"

#include <utility>
#include <vector>

using storage_t = sygraph::graph::detail::CSRStorage<sygraph::memory::space::shared, uint, uint, float>;

int main() {
  auto q = sygraph::tests::makeQueue();

  // A rectangular 2 x 5 matrix: the view reports rows and entries, columns may exceed the row count.
  sygraph::formats::CSR<float, uint, uint> csr({0, 2, 3}, {4, 1, 3}, {1.f, 2.f, 3.f});

  storage_t a(q, csr);
  assert(!a.empty());
  auto view = a.view();
  assert(view.getVertexCount() == 2);
  assert(view.getEdgeCount() == 3);
  assert(view.getDegree(0) == 2);
  assert(view.getDestinationVertex(0) == 4);
  assert(view.getEdgeWeight(2) == 3.f);

  // Moving transfers ownership; the moved-from storage owns nothing and frees nothing.
  storage_t b(std::move(a));
  assert(a.empty());
  assert(!b.empty());
  assert(b.view()._column_indices == view._column_indices);

  storage_t c;
  assert(c.empty());
  c = std::move(b);
  assert(b.empty());
  assert(c.view().getDestinationVertex(1) == 1);

  // The device view of the storage works inside a kernel.
  std::vector<uint> degrees(2);
  {
    sycl::buffer<uint> buf(degrees.data(), sycl::range<1>{2});
    auto v = c.view();
    q.submit([&](sycl::handler& h) {
       sycl::accessor out{buf, h, sycl::write_only};
       h.parallel_for(sycl::range<1>{2}, [=](sycl::id<1> i) { out[i] = static_cast<uint>(v.getDegree(i[0])); });
     }).wait();
  }
  assert(degrees[0] == 2 && degrees[1] == 1);

  return 0;
}
