/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>

#include <sycl/sycl.hpp>

#include <sygraph/graph/concepts.hpp>
#include <sygraph/graph/impls/graph_csr_device.hpp>

namespace sygraph {
namespace graph {
namespace detail {

/**
 * @brief One side of a hypergraph, seen by the operators as an ordinary graph.
 *
 * Returned by HypergraphCSR::vertices() and HypergraphCSR::hyperedges(). On the vertex side the rows are vertices and the
 * neighbours are hyperedges (the CSR of the incidence matrix H); on the hyperedge side the rows are hyperedges and the
 * neighbours are vertices (the CSC of H). The inverse view is always the other side.
 *
 * It satisfies graph::detail::TraversableConcept, so advance, filter, for and intersection take it unchanged:
 *
 * @code
 * auto vf = frontier::makeFrontier<frontier_view::vertex, frontier_type::mlb>(q, H.vertices());    // n bits
 * auto ef = frontier::makeFrontier<frontier_view::vertex, frontier_type::mlb>(q, H.hyperedges());  // m bits
 * operators::advance::frontier<load_balancer::workgroup_mapped, frontier_view::vertex, frontier_view::vertex>(
 *     H.vertices(), vf, ef, [=](auto v, auto e, auto pin, auto w) { return true; });
 * @endcode
 *
 * A side view owns nothing: it is valid while its HypergraphCSR is alive.
 */
template<typename IndexT, typename OffsetT, typename ValueT>
class SideView {
public:
  using vertex_t = IndexT;  ///< The type of the elements of this side (vertices or hyperedges).
  using edge_t = OffsetT;   ///< The type of pin ids, positions in this side's array.
  using weight_t = ValueT;  ///< The type of pin weights.
  using device_view_t = graph::detail::GraphCSRDevice<IndexT, OffsetT, ValueT>;

  SideView() = default;

  SideView(sycl::queue& q, device_view_t view, device_view_t inverse) : _queue(&q), _view(view), _inverse(inverse) {}

  /// @brief The queue of the hypergraph.
  sycl::queue& getQueue() const { return *_queue; }

  /// @brief Number of elements of this side: vertices on the vertex side, hyperedges on the hyperedge side.
  size_t getVertexCount() const { return _view.getVertexCount(); }

  /// @brief Number of pins.
  size_t getEdgeCount() const { return _view.getEdgeCount(); }

  /// @brief Number of elements of the other side: the range of this side's neighbour ids.
  size_t getDestinationCount() const { return _inverse.getVertexCount(); }

  /// @brief Device view of this side, for use inside kernels.
  device_view_t& getDeviceGraph() { return _view; }
  const device_view_t& getDeviceGraph() const { return _view; }

  /// @brief Device view of the other side, used by pull advance.
  device_view_t& getInverseDeviceGraph() { return _inverse; }
  const device_view_t& getInverseDeviceGraph() const { return _inverse; }

private:
  sycl::queue* _queue = nullptr;
  device_view_t _view{};
  device_view_t _inverse{};
};

static_assert(TraversableConcept<SideView<uint32_t, uint32_t, float>>);

} // namespace detail
} // namespace graph
} // namespace sygraph
