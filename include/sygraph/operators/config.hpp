/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

namespace sygraph {
/**
 * @brief Graph operators: advance, filter, compute and intersection.
 */
namespace operators {

/**
 * @brief Strategy an advance operator uses to distribute the edges of the active vertices over work-items.
 */
enum class load_balancer {
  workitem_mapped,  /**< One work-item per active vertex visits all its edges. Push only, sparse input frontier only. Unbalanced on skewed graphs. */
  subgroup_mapped,  /**< A sub-group splits the edges of one vertex per work-item, with a sub-group prefix sum and no work-group barriers. Push only, sparse input frontier only. Suits low-degree graphs. */
  workgroup_mapped, /**< A work-group splits the edges of a tile of vertices evenly, using a prefix sum of their degrees. The default choice. */
  bucketing,        /**< Vertices are bucketed by degree and processed by a work-group, a sub-group or a single work-item. */
  automatic,        /**< `subgroup_mapped` for push advances over a sparse frontier on graphs whose average degree is below `automatic_degree_threshold`, `workgroup_mapped` otherwise. */
};

/// @brief Average degree (edges / vertices) below which `load_balancer::automatic` picks `subgroup_mapped`.
inline constexpr double automatic_degree_threshold = 8.0;

/**
 * @brief Direction in which an advance operator traverses the edges.
 */
enum class direction {
  push,     /**< Visit the out-edges of the vertices in the frontier; on success, the destination is inserted. */
  pull,     /**< Visit the in-edges of the vertices outside the frontier, from sources inside it; on success, the vertex is inserted and stops scanning (short-circuit). */
  pull_all, /**< As `pull`, but every valid in-edge is processed (no short-circuit). */
};

/// @brief Returns whether `D` traverses the inverse graph (`pull` or `pull_all`).
template<direction D>
constexpr bool is_pull() { return D == direction::pull || D == direction::pull_all; }

/// @brief Returns whether `D` stops scanning a vertex's edges after the first success (`pull`).
template<direction D>
constexpr bool is_short_circuit() { return D == direction::pull; }
} // namespace operators

/**
 * @brief Values for the `expected_size` argument of the operators, which sets the number of work-items they launch.
 *
 * A positive value is used directly as the global size.
 */
namespace frontier::size {

/// @brief Type of the `expected_size` argument.
using frontier_size_t = int;

/// @brief Read the number of active frontier words from the device. Exact, but requires a device-to-host copy.
constexpr frontier_size_t fetch_from_memory = -1;
/// @brief Like `fetch_from_memory`, but the MLB input frontier's active list is used as it is, without rebuilding it.
constexpr frontier_size_t reuse_active_list = -2;
/// @brief Launch one work-group per compute unit; the work-groups loop over the frontier. No copy needed.
constexpr frontier_size_t infer_from_device = 0;

} // namespace frontier::size

} // namespace sygraph
