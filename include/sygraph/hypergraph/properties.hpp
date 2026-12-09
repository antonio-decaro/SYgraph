/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

namespace sygraph {
namespace hypergraph {

/**
 * @brief Properties of a hypergraph.
 *
 * Hypergraphs are undirected in this version: a hyperedge is a set of vertices, with no tail or head.
 */
struct Properties {
  bool weighted_pins{false};       ///< Whether each incidence (vertex, hyperedge) carries its own weight.
  bool weighted_hyperedges{false}; ///< Whether each hyperedge carries a weight.
};

} // namespace hypergraph
} // namespace sygraph
