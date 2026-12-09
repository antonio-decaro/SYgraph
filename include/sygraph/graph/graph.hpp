/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <memory>
#include <sycl/sycl.hpp>

#include <sygraph/graph/properties.hpp>


namespace sygraph {
namespace graph {


/**
 * @class Graph
 * @brief Abstract base class representing a graph.
 *
 * This class provides the host-side interface for graph queries and properties.
 * It is intended to be subclassed to provide specific graph implementations.
 * Use graph::build::fromCSR() to create a graph.
 *
 * @tparam VertexT The type of the vertex identifiers.
 * @tparam EdgeT The type of the edge identifiers.
 * @tparam WeightT The type of the edge weights.
 *
 * @note This class is abstract and cannot be instantiated directly.
 */
template<typename VertexT, typename EdgeT, typename WeightT>
class Graph {
public:
  /// @brief Constructs a graph with the given properties.
  Graph(Properties properties) : _properties(properties) {}
  Graph() = default;

  ~Graph() = default;

  /// @brief Returns the properties the graph was built with.
  const Properties& getProperties() const { return _properties; }

  /// @brief Returns the number of vertices.
  virtual inline size_t getVertexCount() const = 0;

  /// @brief Returns the number of edges. An undirected edge stored in both directions counts twice.
  virtual inline size_t getEdgeCount() const = 0;

  /// @brief Returns the out-degree of a vertex.
  virtual inline size_t getDegree(VertexT vertex) const = 0;

  /// @brief Returns the identifier of the first out-edge of a vertex, i.e. its row offset (not a neighbour vertex).
  /// @note Renamed from `getFirstNeighbor()` after 2026.1.0.
  virtual inline EdgeT getFirstEdge(VertexT vertex) const = 0;

  /// @brief Returns the source vertex of an edge.
  virtual inline VertexT getSourceVertex(EdgeT edge) const = 0;

  /// @brief Returns the destination vertex of an edge.
  virtual inline VertexT getDestinationVertex(EdgeT edge) const = 0;

  /// @brief Returns the weight of an edge.
  virtual inline WeightT getEdgeWeight(EdgeT edge) const = 0;

private:
  graph::Properties _properties;
};

namespace detail {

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

template<typename GraphT>
concept GraphConcept = requires(GraphT g) {
  { g.getQueue() } -> std::convertible_to<sycl::queue>;
  { g.getDeviceGraph() };
  { g.getInverseDeviceGraph() };
  { g.getProperties() } -> std::convertible_to<Properties>;
} && detail::DeviceGraphConcept<GraphT>;

} // namespace detail

} // namespace graph
} // namespace sygraph