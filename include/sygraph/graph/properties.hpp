/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

namespace sygraph {


/**
 * @namespace graph
 * The graph namespace contains classes and functions related to graph structures and algorithms.
 */
namespace graph {


/**
 * @struct Properties
 * @brief A structure to hold properties of a graph.
 *
 * This structure contains properties that define the characteristics of a graph.
 *
 * The readers fill it from the input file; pass it on to graph::build::fromCSR().
 *
 * @var Properties::directed
 * Indicates whether the graph is directed. For a directed graph, the device graph also stores the transposed CSR
 * (incoming edges), which pull-direction operators traverse. For an undirected graph, the CSR must already contain
 * every edge in both directions, and the inverse graph shares its storage.
 *
 * @var Properties::weighted
 * Indicates whether the edge weights are meaningful. If false, every weight is 1.
 */
struct Properties {
  bool directed{false};
  bool weighted{false};
};

/**
 * @brief Properties of a hypergraph.
 *
 * Hypergraphs are undirected in this version: a hyperedge is a set of vertices, with no tail or head.
 */
struct HypergraphProperties {
  bool weighted_pins{false};       ///< Whether each incidence (vertex, hyperedge) carries its own weight.
  bool weighted_hyperedges{false}; ///< Whether each hyperedge carries a weight.
};

} // namespace graph
} // namespace sygraph