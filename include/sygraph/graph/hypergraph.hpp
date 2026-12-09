/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>

#include <sygraph/graph/properties.hpp>

namespace sygraph {
namespace graph {

/**
 * @class Hypergraph
 * @brief Abstract base class representing a hypergraph.
 *
 * This class provides the host-side interface for hypergraph queries and properties, as Graph does for graphs.
 * It is intended to be subclassed to provide specific hypergraph implementations.
 * Use graph::build::fromIncidence() to create a hypergraph.
 *
 * Vertices and hyperedges share one identifier type, `VertexT`, so vertex and hyperedge frontiers share a type.
 * A pin is one (vertex, hyperedge) incidence; `EdgeT` identifies pins.
 *
 * @tparam VertexT The type of the vertex and hyperedge identifiers.
 * @tparam EdgeT The type of the pin identifiers.
 * @tparam WeightT The type of the pin and hyperedge weights.
 *
 * @note This class is abstract and cannot be instantiated directly.
 */
template<typename VertexT, typename EdgeT, typename WeightT>
class Hypergraph {
public:
  /// @brief Constructs a hypergraph with the given properties.
  Hypergraph(HypergraphProperties properties) : _properties(properties) {}
  Hypergraph() = default;

  ~Hypergraph() = default;

  /// @brief Returns the properties the hypergraph was built with.
  const HypergraphProperties& getProperties() const { return _properties; }

  /// @brief Returns the number of vertices, n.
  virtual inline size_t getVertexCount() const = 0;

  /// @brief Returns the number of hyperedges, m.
  virtual inline size_t getHyperedgeCount() const = 0;

  /// @brief Returns the number of pins, i.e. of (vertex, hyperedge) incidences.
  virtual inline size_t getPinCount() const = 0;

  /// @brief Returns the number of hyperedges that contain a vertex.
  virtual inline size_t getDegree(VertexT vertex) const = 0;

  /// @brief Returns the number of vertices of a hyperedge.
  virtual inline size_t getCardinality(VertexT hyperedge) const = 0;

private:
  graph::HypergraphProperties _properties;
};

} // namespace graph
} // namespace sygraph
