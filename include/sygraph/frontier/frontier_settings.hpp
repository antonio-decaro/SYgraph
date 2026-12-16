/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

namespace sygraph {
namespace frontier {

/**
 * @brief Enumeration representing the different views of the frontier.
 */
enum class frontier_view {
  graph,  /**< Every vertex of the graph is processed; no frontier is read. */
  vertex, /**< The frontier holds vertices. */
  edge,   /**< The frontier holds edges. */
  none,   /**< No frontier: for an output, the functor's result is discarded. */
};

/**
 * @brief Enumeration representing the different types of frontiers.
 */
enum class frontier_type {
  bitmap, /**< Single-level bitmap. Deprecated: only needed by intersection::execute and the workitem_mapped advance. */
  mlb,    /**< Multi-level bitmap: a bitmap plus a summary bitmap of the words that may hold elements. Recommended. */
  sparse, /**< List of the elements plus a flat bitmap: per-level costs proportional to the frontier. For high-diameter graphs. */
  none,   /**< Dummy frontier. Should not use. */
};

} // namespace frontier
} // namespace sygraph