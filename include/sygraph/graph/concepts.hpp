/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <concepts>
#include <functional>
#include <type_traits>
#include <utility>

#include <sycl/sycl.hpp>

#include <sygraph/graph/properties.hpp>

namespace sygraph {
namespace graph {
namespace detail {

/**
 * @brief Requirements on a device view: the trivially copyable handle that kernels and operator functors capture.
 *
 * The view describes a sparse matrix in CSR form. Rows are the elements a frontier holds; the column indices are the
 * neighbours. Rows and columns need not have the same range: a hypergraph side view, for instance, has vertices as
 * rows and hyperedges as columns.
 */
template<typename DeviceGraphT>
concept DeviceGraphConcept = requires(DeviceGraphT g) {
  { g.getVertexCount() } -> std::convertible_to<size_t>;
  { g.getEdgeCount() } -> std::convertible_to<size_t>;
  { g.getDegree(std::declval<typename DeviceGraphT::vertex_t>()) } -> std::convertible_to<size_t>;
  { g.getFirstEdge(std::declval<typename DeviceGraphT::vertex_t>()) } -> std::convertible_to<typename DeviceGraphT::edge_t>;
  { g.getSourceVertex(std::declval<typename DeviceGraphT::edge_t>()) } -> std::convertible_to<typename DeviceGraphT::vertex_t>;
  { g.getDestinationVertex(std::declval<typename DeviceGraphT::edge_t>()) } -> std::convertible_to<typename DeviceGraphT::vertex_t>;
  { g.getEdgeWeight(std::declval<typename DeviceGraphT::edge_t>()) } -> std::convertible_to<typename DeviceGraphT::weight_t>;
  {
    g.getIntersectionCount(std::declval<typename DeviceGraphT::vertex_t>(),
                           std::declval<typename DeviceGraphT::vertex_t>(),
                           std::function<void(typename DeviceGraphT::vertex_t)>())
  } -> std::convertible_to<size_t>;
};

/**
 * @brief What the operators (advance, filter, for, intersection) require from the object they traverse.
 *
 * `getVertexCount()` is the number of rows of the device view: the elements an operator launches over and a frontier
 * built with `frontier_view::vertex` holds. `getEdgeCount()` is the number of stored entries.
 *
 * Graphs (`GraphCSR`) and hypergraph side views (`HypergraphCSR::vertices()` and `hyperedges()`) satisfy it.
 */
template<typename T>
concept TraversableConcept = requires(T& g) {
  typename T::vertex_t;
  typename T::edge_t;
  typename T::weight_t;
  { g.getQueue() } -> std::convertible_to<sycl::queue>;
  { g.getVertexCount() } -> std::convertible_to<size_t>;
  { g.getEdgeCount() } -> std::convertible_to<size_t>;
  requires DeviceGraphConcept<std::remove_cvref_t<decltype(g.getDeviceGraph())>>;
  requires DeviceGraphConcept<std::remove_cvref_t<decltype(g.getInverseDeviceGraph())>>;
};

/**
 * @brief A host graph: traversable, with properties, and answering the device-view queries on the host too.
 */
template<typename GraphT>
concept GraphConcept = TraversableConcept<GraphT> && requires(GraphT g) {
  { g.getProperties() } -> std::convertible_to<Properties>;
} && DeviceGraphConcept<GraphT>;

/**
 * @brief A host hypergraph: a vertex count, a hyperedge count, and two traversable side views, `vertices()` (vertices as
 *        rows, their hyperedges as columns) and `hyperedges()` (hyperedges as rows, their vertices as columns).
 *
 * `HypergraphCSR` satisfies it; a graph does not, since it has no hyperedges and no side views.
 */
template<typename HypergraphT>
concept HypergraphConcept = requires(HypergraphT& h) {
  { h.getQueue() } -> std::convertible_to<sycl::queue>;
  { h.getVertexCount() } -> std::convertible_to<size_t>;
  { h.getHyperedgeCount() } -> std::convertible_to<size_t>;
  requires TraversableConcept<std::remove_cvref_t<decltype(h.vertices())>>;
  requires TraversableConcept<std::remove_cvref_t<decltype(h.hyperedges())>>;
};

} // namespace detail
} // namespace graph
} // namespace sygraph
