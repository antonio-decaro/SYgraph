/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <sycl/sycl.hpp>

#include <sygraph/frontier/frontier.hpp>
#include <sygraph/frontier/frontier_settings.hpp>
#include <sygraph/graph/graph.hpp>
#include <sygraph/operators/advance/advance.hpp>
#include <sygraph/operators/advance/workgroup_mapped.hpp>
#include <sygraph/operators/config.hpp>
#include <sygraph/utils/config.hpp>
#include <sygraph/utils/device.hpp>
#include <sygraph/utils/memory.hpp>
#ifdef ENABLE_PROFILING
#include <sygraph/utils/profiler.hpp>
#endif

namespace sygraph {
namespace operators {
namespace advance {

/**
 * @brief Device-side information that traverse() passes to its functor.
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
  /// Levels run between two checks of whether the frontier is empty. Each check is one host synchronisation; levels run
  /// after the frontier became empty do no work, so larger values trade a few empty launches for fewer synchronisations.
  size_t check_every = 4;
  /// Stop after this many levels, even if the frontier is not empty.
  size_t max_levels = std::numeric_limits<size_t>::max();
  /// Run small frontiers in a single work-group that expands several levels per launch (see fused_threshold).
  bool fused = true;
  /// Frontier size up to which a level runs in fused mode. 0 picks a default from the work-group size and the local
  /// memory available; larger values are capped by the local memory.
  size_t fused_threshold = 0;
  /// Frontier size above which a level runs in dense mode: plain bitmap advance, no vertex list, one host
  /// synchronisation per level. Dense levels insert millions of vertices, where listing each one costs more than it
  /// saves. 0 picks the default, a 64th of the vertices.
  size_t dense_threshold = 0;
};

/**
 * @brief Result of traverse().
 */
struct TraverseResult {
  size_t levels = 0;       ///< Number of non-empty levels expanded.
  size_t fused_levels = 0; ///< How many of them ran in fused mode.
  size_t dense_levels = 0; ///< How many of them ran in dense mode.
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

/// @brief Local memory the fused kernel can use, kept below what every backend grants without opt-in.
inline size_t fusedLocalMemoryBudget(sycl::queue& q) {
  constexpr size_t portable_limit = 48 * 1024;
  const size_t reported = q.get_device().get_info<sycl::info::device::local_mem_size>();
  return std::min(reported, portable_limit);
}

/**
 * @brief Expands levels in one work-group, starting from `in`, until the next frontier is empty, holds more than
 *        `limit` vertices, or `max_level` is reached.
 *
 * The current level is kept in local memory. Discovered vertices are inserted into the global `out` frontier (which
 * deduplicates them and, since it tracks insertions, lists them), and copied into a local queue; after a barrier the
 * expanded frontier is reset word by word, and the two global frontiers swap roles. When the kernel stops, the last
 * level reached is in `in` if the number of levels run is even, in `out` otherwise, and the other frontier is empty.
 *
 * `result` receives {levels run, size of the last frontier}.
 */
template<typename GraphT, typename FrontierT, typename LambdaT>
sycl::event launchFused(GraphT& graph,
                        FrontierT& in,
                        FrontierT& out,
                        const LambdaT& functor,
                        uint32_t first_level,
                        uint32_t max_level,
                        uint32_t limit,
                        uint32_t* result) {
  sycl::queue& q = graph.getQueue();
  auto graph_dev = graph.getDeviceGraph();
  using vertex_t = typename decltype(graph_dev)::vertex_t;
  using edge_t = typename decltype(graph_dev)::edge_t;
  using element_t = typename FrontierT::type_t;
  using bitmap_t = typename FrontierT::bitmap_type;

  const size_t wg_size = sygraph::config::getWorkGroupSize(q);
  const sycl::range<1> local{wg_size};
  const uint32_t range = static_cast<uint32_t>(in.getBitmapRange());
  constexpr size_t levels = 2; // FrontierMLB default
  auto first = in.getDeviceFrontier();
  auto second = out.getDeviceFrontier();

  return q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<vertex_t, 1> vertices{local, cgh};
    sycl::local_accessor<edge_t, 1> start_edges{local, cgh};
    sycl::local_accessor<uint32_t, 1> scan_begins{local, cgh};
    sycl::local_accessor<uint32_t, 1> scan_ends{local, cgh};
    sycl::local_accessor<element_t, 1> queue_a{sycl::range<1>{limit}, cgh};
    sycl::local_accessor<element_t, 1> queue_b{sycl::range<1>{limit}, cgh};
    sycl::local_accessor<uint32_t, 1> next_size{sycl::range<1>{1}, cgh};

    cgh.parallel_for(sycl::nd_range<1>{local, local}, [=](sycl::nd_item<1> item) {
      const auto group = item.get_group();
      const size_t lid = item.get_local_linear_id();
      const TileScratch<vertex_t, edge_t> scratch{vertices, start_edges, scan_begins, scan_ends};

      auto current_frontier = first;
      auto next_frontier = second;
      element_t* current = &queue_a[0];
      element_t* next = &queue_b[0];

      // The host only launches this kernel when the input list fits.
      uint32_t current_size = current_frontier.getVertexList().size();
      for (uint32_t i = static_cast<uint32_t>(lid); i < current_size; i += static_cast<uint32_t>(wg_size)) {
        current[i] = current_frontier.getVertexList()[i];
      }

      uint32_t level = first_level;
      uint32_t levels_run = 0;
      while (true) {
        if (group.leader()) { next_size[0] = 0; }
        sycl::group_barrier(group);

        const TraversalContext ctx{level};
        for (uint32_t tile = 0; tile < current_size; tile += static_cast<uint32_t>(wg_size)) {
          const uint32_t i = tile + static_cast<uint32_t>(lid);
          const bool active = i < current_size;
          const vertex_t vertex = active ? static_cast<vertex_t>(current[i]) : vertex_t{0};
          processTile(
              item,
              graph_dev,
              vertex,
              active,
              scratch,
              [](uint32_t) { return false; },
              [&](uint32_t, vertex_t src, vertex_t dst, edge_t edge, const auto& weight) {
                if (!callWithContext(functor, src, dst, edge, weight, ctx)) { return; }
                if (!next_frontier.tryInsert(dst)) { return; }
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group> size_ref(next_size[0]);
                const uint32_t slot = size_ref.fetch_add(1U);
                if (slot < limit) { next[slot] = static_cast<element_t>(dst); }
              });
        }

        // Reset the expanded frontier: its words hold only the listed (current) vertices.
        for (uint32_t i = static_cast<uint32_t>(lid); i < current_size; i += static_cast<uint32_t>(wg_size)) {
          size_t idx = static_cast<size_t>(current[i]);
          for (size_t l = 0; l < levels; l++) {
            idx /= range;
            sycl::atomic_ref<bitmap_t, sycl::memory_order::relaxed, sycl::memory_scope::device> word(current_frontier.getData(l)[idx]);
            word.store(static_cast<bitmap_t>(0));
          }
        }
        if (group.leader()) {
          sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> count(*current_frontier.getVertexList().getCount());
          count.store(0U);
        }
        sycl::group_barrier(group);

        const uint32_t reached = next_size[0];
        level++;
        levels_run++;
        std::swap(current_frontier, next_frontier);
        std::swap(current, next);
        current_size = reached;
        if (reached == 0 || reached > limit || level >= max_level) { break; }
      }

      if (group.leader()) {
        result[0] = levels_run;
        result[1] = current_size;
      }
    });
  });
}

} // namespace detail

/**
 * @brief Expands a frontier level by level until it is empty, applying `functor` to the out-edges of each level.
 *
 * Level 0 is `frontier`; level `l + 1` holds the vertices `dst` for which `functor(src, dst, edge, weight, ctx)`
 * returned true while expanding level `l` (each vertex is inserted once per level). This is the loop of a push BFS, of
 * the forward phase of BC, and of similar traversals, with the frontier management done for the caller:
 *
 * - no per-level host synchronisation: the frontiers track their insertions, so the next level's work list is built
 *   while expanding the current one and the expanded frontier is reset sparsely; emptiness is checked every
 *   `options.check_every` levels;
 * - small frontiers (up to `options.fused_threshold` vertices) run in a single work-group that expands several levels
 *   per launch, so high-diameter graphs (road networks, meshes) do not pay a launch per level;
 * - large frontiers (above `options.dense_threshold` vertices) run as a plain bitmap advance, without the vertex list,
 *   whose per-insert cost would dominate on the few huge levels of scale-free graphs.
 *
 * The functor runs on the device. It may take a fifth argument, a TraversalContext, whose level() is the level being
 * expanded; use it instead of a level counter captured from the host. In fused mode, the functor of one level may run
 * while other work-items of the same work-group still expand that level, exactly as within one advance.
 *
 * @code
 * auto result = advance::traverse(G, frontier, [=](auto src, auto dst, auto edge, auto weight, auto ctx) -> bool {
 *   if (distances[dst] != unvisited) { return false; }
 *   distances[dst] = ctx.level() + 1;
 *   return true;
 * });
 * @endcode
 *
 * For best performance, use an in-order queue: on an out-of-order queue, every command is waited for before the next.
 *
 * @tparam Lb Load balancer of the multi-work-group levels.
 * @param graph The graph.
 * @param frontier The initial frontier (MLB). Empty when the function returns; its tracking setting is restored.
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
  sycl::queue& q = graph.getQueue();
  TraverseResult result;
  if (options.max_levels == 0) { return result; }
  if (options.check_every == 0) { throw std::invalid_argument("traverse: check_every must be at least 1"); }

  // Wait for every command on out-of-order queues, where commands are not ordered by submission.
  const bool in_order = q.is_in_order();
  auto ordered = [&](sycl::event e) {
    if (!in_order) { e.wait_and_throw(); }
  };

  const bool was_tracking = frontier.isTracking();
  frontier.setTracking(true);
  frontier_t out{q, frontier.getNumElems()};
  out.setTracking(true);
  out.clear();

  // One copy of the functor, captured by value in every kernel.
  const std::decay_t<LambdaT> fn = std::forward<LambdaT>(functor);

  // Fused-mode capacity: two local queues next to processTile()'s scratch.
  using graph_dev_t = std::remove_cvref_t<decltype(graph.getDeviceGraph())>;
  const size_t wg_size = sygraph::config::getWorkGroupSize(q);
  const size_t scratch_bytes = wg_size * (sizeof(typename graph_dev_t::vertex_t) + sizeof(typename graph_dev_t::edge_t) + 2 * sizeof(uint32_t));
  const size_t budget = detail::fusedLocalMemoryBudget(q);
  const size_t queue_capacity = budget > scratch_bytes + 256 ? (budget - scratch_bytes - 256) / (2 * sizeof(T)) : 0;
  const size_t default_threshold = 4 * wg_size;
  const uint32_t fused_limit = static_cast<uint32_t>(
      std::min({queue_capacity, options.fused_threshold == 0 ? default_threshold : options.fused_threshold, static_cast<size_t>(frontier.getNumElems())}));
  const bool fused = options.fused && fused_limit > 0;
  const size_t dense_limit = std::max<size_t>(options.dense_threshold == 0 ? frontier.getNumElems() / 64 : options.dense_threshold, fused ? fused_limit : 0);

  // Host-visible staging: per-level frontier sizes of a batch, and the fused kernel's result.
  uint32_t* sizes = sygraph::memory::detail::memoryAlloc<uint32_t, memory::space::host>(options.check_every, q);
  uint32_t* fused_result = sygraph::memory::detail::memoryAlloc<uint32_t, memory::space::shared>(2, q);

  auto e = frontier.prepareVertexList();
  e.wait_and_throw();
  uint32_t known_size = 0;
  q.copy(frontier.getDeviceFrontier().getVertexList().getCount(), &known_size, 1).wait_and_throw();

  size_t level = 0;
  while (known_size > 0 && level < options.max_levels) {
    if (fused && known_size <= fused_limit) {
      // The kernel starts from the vertex list (rebuilt here only after a dense level).
      frontier.prepareVertexList().wait_and_throw();
      const uint32_t max_level = static_cast<uint32_t>(std::min<size_t>(options.max_levels, std::numeric_limits<uint32_t>::max()));
      auto fe = detail::launchFused(graph, frontier, out, fn, static_cast<uint32_t>(level), max_level, fused_limit, fused_result);
      fe.wait_and_throw();
#ifdef ENABLE_PROFILING
      sygraph::Profiler::addEvent(fe, "traverseFused");
#endif
      const uint32_t levels_run = fused_result[0];
      known_size = fused_result[1];
      if (levels_run % 2 == 1) { sygraph::frontier::swap(frontier, out); }
      level += levels_run;
      result.fused_levels += levels_run;
      continue;
    }

    if (known_size > dense_limit) {
      // Dense level: the bitmap advance, as a hand-written level loop would run it.
      frontier.setTracking(false);
      out.setTracking(false);
      const TraversalContext ctx{static_cast<uint32_t>(level)};
      auto ae = advance::frontier<Lb, sygraph::frontier::frontier_view::vertex, sygraph::frontier::frontier_view::vertex>(
          graph,
          frontier,
          out,
          [=](auto src, auto dst, auto edge, auto weight) -> bool { return detail::callWithContext(fn, src, dst, edge, weight, ctx); },
          sygraph::frontier::size::fetch_from_memory);
      ae.wait_and_throw();
#ifdef ENABLE_PROFILING
      sygraph::Profiler::addEvent(ae, "advance");
#endif
      sygraph::frontier::swap(frontier, out);
      out.clear();
      level++;
      result.dense_levels++;
      known_size = static_cast<uint32_t>(frontier.size());
      if (known_size <= dense_limit) {
        // Back to sparse levels: list the new frontier, and track insertions again.
        frontier.setTracking(true);
        out.setTracking(true);
        out.clear();
      }
      continue;
    }

    // Sparse levels. A frontier approaching the dense threshold is checked every level, so that a fast-growing
    // frontier (as in scale-free graphs) leaves the tracked mode early.
    frontier.setTracking(true);
    out.setTracking(true);
    const size_t check_every = static_cast<size_t>(known_size) * 32 > dense_limit ? 1 : options.check_every;
    const size_t batch = std::min(check_every, options.max_levels - level);
    for (size_t b = 0; b < batch; b++) {
      const TraversalContext ctx{static_cast<uint32_t>(level + b)};
      auto ae = advance::frontier<Lb, sygraph::frontier::frontier_view::vertex, sygraph::frontier::frontier_view::vertex>(
          graph,
          frontier,
          out,
          [=](auto src, auto dst, auto edge, auto weight) -> bool { return detail::callWithContext(fn, src, dst, edge, weight, ctx); },
          sygraph::frontier::size::infer_from_device);
      ordered(ae);
#ifdef ENABLE_PROFILING
      sygraph::Profiler::addEvent(ae, "advance");
#endif
      auto ce = q.submit([&](sycl::handler& cgh) {
        cgh.depends_on(ae);
        cgh.copy(out.getDeviceFrontier().getVertexList().getCount(), sizes + b, 1);
      });
      ordered(ce);
      sygraph::frontier::swap(frontier, out);
      ordered(out.clearAsync());
    }
    q.wait_and_throw();

    // The first empty level ends the traversal; the levels after it did no work.
    size_t done = batch;
    for (size_t b = 0; b < batch; b++) {
      if (sizes[b] == 0) {
        done = b + 1;
        break;
      }
    }
    level += done;
    known_size = sizes[done - 1];
  }

  // The frontier holds the last level reached (empty unless max_levels stopped the traversal).
  result.levels = level;
  sygraph::memory::detail::releaseUSM(sizes, q);
  sygraph::memory::detail::releaseUSM(fused_result, q);
  frontier.setTracking(was_tracking);
  return result;
}

} // namespace advance
} // namespace operators
} // namespace sygraph
