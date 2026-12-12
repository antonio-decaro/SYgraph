/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <limits>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <sygraph/frontier/frontier.hpp>
#include <sygraph/frontier/frontier_settings.hpp>
#include <sygraph/graph/graph.hpp>
#include <sygraph/operators/advance/advance.hpp>
#include <sygraph/operators/config.hpp>
#ifdef ENABLE_PROFILING
#include <sygraph/utils/profiler.hpp>
#endif

namespace sygraph {
namespace operators {
namespace advance {

/**
 * @brief Device-side information that traverse() and traverseAsync() pass to their functor.
 */
class TraversalContext {
public:
  TraversalContext() = default;
  explicit TraversalContext(uint32_t level) : _level(level) {}

  /// @brief The level being expanded: 0 for the initial frontier, 1 for the vertices it reached, and so on.
  SYCL_EXTERNAL inline uint32_t level() const { return _level; }

private:
  uint32_t _level = 0;
};

/**
 * @brief Options of traverse().
 */
struct TraverseOptions {
  /// Stop after this many levels, even if the frontier is not empty.
  size_t max_levels = std::numeric_limits<size_t>::max();
};

/**
 * @brief Result of traverse() and traverseAsync().
 */
struct TraverseResult {
  size_t levels = 0;       ///< Number of non-empty levels expanded.
  size_t fused_levels = 0; ///< traverseAsync() only: how many of them ran in fused mode.
};

namespace detail {

/// @brief Calls `functor` with the context when it takes one, without it otherwise.
template<typename LambdaT, typename VertexT, typename EdgeT, typename WeightT>
SYCL_EXTERNAL inline bool
callWithContext(const LambdaT& functor, VertexT src, VertexT dst, EdgeT edge, const WeightT& weight, const TraversalContext& ctx) {
  if constexpr (std::is_invocable_v<const LambdaT&, VertexT, VertexT, EdgeT, WeightT, TraversalContext>) {
    return functor(src, dst, edge, weight, ctx);
  } else {
    return functor(src, dst, edge, weight);
  }
}

} // namespace detail

/**
 * @brief Expands a frontier level by level until it is empty, applying `functor` to the out-edges of each level.
 *
 * Level 0 is `frontier`; level `l + 1` holds the vertices `dst` for which `functor(src, dst, edge, weight, ctx)`
 * returned true while expanding level `l` (each vertex is inserted once per level). This is the loop of a push BFS, of
 * the forward phase of BC, and of similar traversals, written once:
 *
 * @code
 * while (!in.empty()) { advance(in, out); swap(in, out); out.clear(); }
 * @endcode
 *
 * Each level is one bitmap advance followed by a host synchronisation. This suits graphs whose few levels are large,
 * such as scale-free graphs. For graphs with many small levels (road networks, meshes), use traverseAsync().
 *
 * The functor runs on the device. It may take a fifth argument, a TraversalContext, whose level() is the level being
 * expanded; use it instead of a level counter captured from the host.
 *
 * @code
 * auto result = advance::traverse(G, frontier, [=](auto src, auto dst, auto edge, auto weight, auto ctx) -> bool {
 *   if (distances[dst] != unvisited) { return false; }
 *   distances[dst] = ctx.level() + 1;
 *   return true;
 * });
 * @endcode
 *
 * @tparam Lb The load balancer of the advance.
 * @param graph The graph.
 * @param frontier The initial frontier (MLB). Empty when the function returns, unless `max_levels` stopped it.
 * @param functor `bool(src, dst, edge, weight[, TraversalContext])`.
 * @param options See TraverseOptions.
 * @return The number of levels expanded.
 */
template<load_balancer Lb = load_balancer::workgroup_mapped, typename GraphT, typename T, typename LambdaT>
TraverseResult traverse(GraphT& graph,
                        sygraph::frontier::Frontier<T, sygraph::frontier::frontier_type::mlb>& frontier,
                        LambdaT&& functor,
                        const TraverseOptions& options = {}) {
  using frontier_t = sygraph::frontier::Frontier<T, sygraph::frontier::frontier_type::mlb>;
  frontier_t out{graph.getQueue(), frontier.getNumElems()};
  const std::decay_t<LambdaT> fn = std::forward<LambdaT>(functor);

  size_t level = 0;
  while (level < options.max_levels && !frontier.empty()) {
    const TraversalContext ctx{static_cast<uint32_t>(level)};
    auto e = advance::frontier<Lb, sygraph::frontier::frontier_view::vertex, sygraph::frontier::frontier_view::vertex>(
        graph,
        frontier,
        out,
        [=](auto src, auto dst, auto edge, auto weight) -> bool { return detail::callWithContext(fn, src, dst, edge, weight, ctx); },
        sygraph::frontier::size::fetch_from_memory);
    e.waitAndThrow();
#ifdef ENABLE_PROFILING
    sygraph::Profiler::addEvent(e, "advance");
#endif
    sygraph::frontier::swap(frontier, out);
    out.clear();
    level++;
  }

  TraverseResult result;
  result.levels = level;
  return result;
}

} // namespace advance
} // namespace operators
} // namespace sygraph
