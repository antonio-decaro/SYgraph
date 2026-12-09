#include "test_utils.hpp"
#include <sycl/sycl.hpp>
#include <sygraph/sygraph.hpp>

// Compile-time check that the static graph satisfies both the operator concept and the host graph concept.
using graph_t = sygraph::graph::detail::GraphCSR<sygraph::memory::space::shared, uint32_t, uint32_t, float>;
static_assert(sygraph::graph::detail::TraversableConcept<graph_t>);
static_assert(sygraph::graph::detail::GraphConcept<graph_t>);
static_assert(sygraph::graph::detail::DeviceGraphConcept<sygraph::graph::detail::GraphCSRDevice<uint32_t, uint32_t, float>>);

// A type with only a queue and counts is not traversable: operators also need the device views.
struct NotTraversable {
  using vertex_t = uint32_t;
  using edge_t = uint32_t;
  using weight_t = float;
  sycl::queue& getQueue();
  size_t getVertexCount() const;
  size_t getEdgeCount() const;
};
static_assert(!sygraph::graph::detail::TraversableConcept<NotTraversable>);

int main() { return 0; }
