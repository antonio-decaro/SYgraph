/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <concepts>
#include <stdexcept>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <sygraph/frontier/frontier.hpp>
#include <sygraph/graph/graph.hpp>
#include <sygraph/operators/config.hpp>
#include <sygraph/utils/config.hpp>
#include <sygraph/utils/device.hpp>
#include <sygraph/utils/kernel.hpp>
#include <sygraph/utils/types.hpp>
#ifdef ENABLE_PROFILING
#include <sygraph/utils/profiler.hpp>
#endif

namespace sygraph {
namespace operators {
namespace advance {
namespace detail {

struct AdvanceContextState {
  size_t group_offset;
  uint16_t coarsening_factor;
  uint32_t offsets_size;
  sycl::nd_item<1> item;
};

template<sygraph::frontier::frontier_view IFW,
         sygraph::frontier::frontier_view OFW,
         sygraph::operators::direction Direction,
         typename InFrontierDevT,
         typename OutFrontierDevT,
         typename VertexT>
struct AdvanceContextBase {
  using vertex_t = VertexT; ///< The graph's vertex type.

  size_t limit;
  InFrontierDevT in_dev_frontier;
  OutFrontierDevT out_dev_frontier;

  /// Whether work-items map to the entries of the input frontier's vertex list instead of to the bits of its active words.
  bool use_vertex_list = false;

  AdvanceContextBase(size_t limit, InFrontierDevT in_dev_frontier, OutFrontierDevT out_dev_frontier, bool use_vertex_list = false)
      : limit(limit), in_dev_frontier(in_dev_frontier), out_dev_frontier(out_dev_frontier), use_vertex_list(use_vertex_list) {}

  SYCL_EXTERNAL inline bool needToProcess(const AdvanceContextState& state) const {
    return (state.group_offset * state.coarsening_factor < state.offsets_size);
  }

  SYCL_EXTERNAL inline void completeIteration(AdvanceContextState& state) const { state.group_offset += state.item.get_group_range(0); }

  SYCL_EXTERNAL inline bool check(const AdvanceContextState&, const vertex_t& vertex) const {
    if constexpr (IFW == sygraph::frontier::frontier_view::vertex) {
      return vertex < limit && ((Direction == sygraph::operators::direction::push) == in_dev_frontier.check(vertex));
    } else if constexpr (IFW == sygraph::frontier::frontier_view::graph) {
      return vertex < limit;
    } else {
      return false;
    }
  }

  SYCL_EXTERNAL inline bool isValidNeighbor(const AdvanceContextState&, const vertex_t& neighbor) const {
    if constexpr (sygraph::operators::is_pull<Direction>()) {
      if constexpr (IFW == sygraph::frontier::frontier_view::graph) {
        return true;  // graph-view pull: all vertices are valid sources (no frontier filtering)
      } else {
        return in_dev_frontier.check(neighbor);
      }
    } else {
      return true;
    }
  }

  SYCL_EXTERNAL inline void insert(const AdvanceContextState&, const vertex_t& vertex, const vertex_t& neighbor) const {
    if constexpr (OFW == sygraph::frontier::frontier_view::vertex) {
      if constexpr (!sygraph::operators::is_pull<Direction>()) {
        out_dev_frontier.insert(neighbor);
      } else {
        out_dev_frontier.insert(vertex);
      }
    }
  }
};

template<typename GraphDevT, typename InFrontierDevT, typename OutFrontierDevT>
struct AdvanceLaunchSetup {
  sycl::queue& q;
  size_t num_nodes;
  InFrontierDevT in_dev_frontier;
  OutFrontierDevT out_dev_frontier;
  GraphDevT graph_dev;
  size_t coarsening_factor;
  sygraph::detail::kernel::LaunchConfig launch_config;
  bool use_vertex_list; ///< Whether the kernel reads the input frontier's vertex list (see buildVertexListLaunchConfig()).
};

/// @brief Whether `FrontierT` can hand its elements to an operator as a vertex list (MLB frontiers).
template<typename FrontierT>
concept VertexListFrontier = requires(const FrontierT& f) {
  { f.isTracking() } -> std::convertible_to<bool>;
  { f.prepareVertexList() } -> std::convertible_to<sycl::event>;
  f.getDeviceFrontier().getVertexList();
};

/**
 * @brief Launch configuration of an advance that reads the input frontier's vertex list.
 *
 * One work-item per listed vertex. With `infer_from_device`, the grid covers the device once and the work-groups loop
 * over the list, whose length they read on the device, so no host synchronisation is needed.
 */
template<typename InFrontierT>
inline sygraph::detail::kernel::LaunchConfig buildVertexListLaunchConfig(const InFrontierT& in, int expected_size, sycl::queue& q) {
  sygraph::detail::kernel::LaunchConfig config{};
  config.local = {sygraph::config::getWorkGroupSize(q)};
  config.dependency = in.prepareVertexList();

  size_t requested_global = 0;
  if (expected_size > 0) {
    requested_global = static_cast<size_t>(expected_size);
  } else if (expected_size == frontier::size::infer_from_device) {
    requested_global = config.local[0] * sygraph::detail::device::getNumComputeUnits(q);
  } else if (expected_size == frontier::size::fetch_from_memory || expected_size == frontier::size::reuse_active_list) {
    const auto& list = in.getDeviceFrontier().getVertexList();
    uint32_t listed = 0;
    config.dependency.wait_and_throw();
    auto copy_e = q.copy(list.getCount(), &listed, 1);
    copy_e.wait();
#ifdef ENABLE_PROFILING
    sygraph::Profiler::addEvent(copy_e, "frontier_size_fetch");
#endif
    requested_global = std::min(listed, list.getCapacity());
  } else {
    throw std::runtime_error("Invalid expected_size value");
  }
  config.global = {sygraph::detail::kernel::ensureLocalMultiple(requested_global, config.local[0])};
  return config;
}

template<sygraph::frontier::frontier_view InFW, typename GraphT, typename InFrontierT>
inline sygraph::detail::kernel::LaunchConfig
buildAdvanceLaunchConfig(GraphT& graph, const InFrontierT& in, bool pull_advance, int expected_size, size_t coarsening_factor, sycl::queue& q) {
  sygraph::detail::kernel::LaunchConfig config{};
  auto in_dev_frontier = in.getDeviceFrontier();
  if constexpr (InFW == sygraph::frontier::frontier_view::vertex) {
    const size_t bitmap_range = in.getBitmapRange();
    config.local = {bitmap_range * coarsening_factor};
    uint32_t active_size = 0;
    if constexpr (requires { in.computeActiveFrontier(pull_advance); }) {
      if (expected_size == frontier::size::reuse_active_list) {
        if (pull_advance) { throw std::runtime_error("frontier::size::reuse_active_list applies to the push advance only"); }
      } else {
        config.dependency = in.computeActiveFrontier(pull_advance);
      }
    } else {
      active_size = static_cast<uint32_t>(in.computeActiveFrontier());
    }

    size_t requested_global = 0;
    if (expected_size > 0) {
      requested_global = static_cast<size_t>(expected_size);
    } else if (expected_size == frontier::size::infer_from_device) {
      // `coarsening_factor` is already encoded in the work-group width:
      // each work-group covers `coarsening_factor` bitmap-offset integers.
      requested_global = config.local[0] * sygraph::detail::device::getNumComputeUnits(q);
    } else if (expected_size == frontier::size::fetch_from_memory || expected_size == frontier::size::reuse_active_list) {
      if constexpr (requires { in.computeActiveFrontier(pull_advance); }) {
        config.dependency.wait_and_throw();
        auto copy_e = q.copy(in_dev_frontier.getOffsetsSize(), &active_size, 1);
        copy_e.wait();
#ifdef ENABLE_PROFILING
        sygraph::Profiler::addEvent(copy_e, "frontier_size_fetch");
#endif
      }
      requested_global = static_cast<size_t>(active_size) * bitmap_range;
    } else {
      throw std::runtime_error("Invalid expected_size value");
    }

    config.global = {sygraph::detail::kernel::ensureLocalMultiple(requested_global, config.local[0])};
  } else if constexpr (InFW == sygraph::frontier::frontier_view::graph) {
    config.local = {sygraph::config::getWorkGroupSize(q)};
    const size_t requested_global = graph.getVertexCount();
    config.global = {sygraph::detail::kernel::ensureLocalMultiple(requested_global, config.local[0])};
  } else {
    throw std::runtime_error("Invalid frontier view for compute operation.");
  }

  return config;
}

template<sygraph::frontier::frontier_view InFW,
         sygraph::operators::direction Direction,
         graph::detail::GraphConcept GraphT,
         typename InFrontierT,
         typename OutFrontierT>
inline auto prepareAdvanceLaunch(GraphT& graph, const InFrontierT& in, const OutFrontierT& out, int expected_size, bool allow_vertex_list = false) {
  // Pull visits the vertices outside the frontier, which needs the inverted active frontier only MLB provides.
  static_assert(
      !sygraph::operators::is_pull<Direction>() || InFW != sygraph::frontier::frontier_view::vertex || requires { in.computeActiveFrontier(true); },
      "Pull advance requires an MLB frontier; the bitmap frontier does not support it.");
  sycl::queue& q = graph.getQueue();
  auto in_dev_frontier = in.getDeviceFrontier();
  auto out_dev_frontier = out.getDeviceFrontier();
  auto graph_dev = graph.getDeviceGraph();
  if constexpr (sygraph::operators::is_pull<Direction>()) { graph_dev = graph.getInverseDeviceGraph(); }

  const size_t coarsening_factor = sygraph::config::getWorkGroupSize(q) / sygraph::detail::device::getSubgroupSize(q);
  const bool pull_advance = sygraph::operators::is_pull<Direction>();
  // A push advance over a frontier that tracks its insertions reads its vertex list: one work-item per element.
  bool use_vertex_list = false;
  if constexpr (InFW == sygraph::frontier::frontier_view::vertex && !sygraph::operators::is_pull<Direction>() && VertexListFrontier<InFrontierT>) {
    use_vertex_list = allow_vertex_list && in.isTracking();
  }
  auto launch_config = [&]() {
    if constexpr (VertexListFrontier<InFrontierT>) {
      if (use_vertex_list) { return buildVertexListLaunchConfig(in, expected_size, q); }
    }
    return buildAdvanceLaunchConfig<InFW>(graph, in, pull_advance, expected_size, coarsening_factor, q);
  }();

  return AdvanceLaunchSetup<decltype(graph_dev), decltype(in_dev_frontier), decltype(out_dev_frontier)>{
      q, graph.getVertexCount(), in_dev_frontier, out_dev_frontier, graph_dev, coarsening_factor, launch_config, use_vertex_list};
}

template<sygraph::frontier::frontier_view InFW, typename GraphT>
using advance_element_t = std::conditional_t<InFW == sygraph::frontier::frontier_view::vertex, typename GraphT::vertex_t, typename GraphT::edge_t>;

} // namespace detail
} // namespace advance
} // namespace operators
} // namespace sygraph
