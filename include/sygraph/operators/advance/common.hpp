/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <stdexcept>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <sygraph/frontier/frontier.hpp>
#include <sygraph/graph/graph.hpp>
#include <sygraph/operators/config.hpp>
#include <sygraph/utils/device.hpp>
#include <sygraph/utils/kernel.hpp>
#include <sygraph/utils/types.hpp>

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

/**
 * @brief Number of elements a pull advance can produce: the columns of the adjacency.
 *
 * Square graphs have as many destinations as vertices. A rectangular adjacency, such as one side of a hypergraph
 * incidence matrix, exposes `getDestinationCount()`.
 */
template<typename GraphT>
inline size_t destinationCount(const GraphT& graph) {
  if constexpr (requires { graph.getDestinationCount(); }) {
    return graph.getDestinationCount();
  } else {
    return graph.getVertexCount();
  }
}

/**
 * @brief Device-side state shared by the advance kernels.
 *
 * With `Candidates = false` (the default), a pull visits the elements outside `in_dev_frontier` and checks their
 * neighbours inside it, so both live in one id space. With `Candidates = true`, `in_dev_frontier` holds the candidate
 * destinations to visit and `source_dev_frontier` the sources to look for, which may live in different id spaces
 * (rectangular pull).
 */
template<sygraph::frontier::frontier_view IFW,
         sygraph::frontier::frontier_view OFW,
         sygraph::operators::direction Direction,
         typename InFrontierDevT,
         typename OutFrontierDevT,
         bool Candidates = false>
struct AdvanceContextBase {
  size_t limit;
  InFrontierDevT in_dev_frontier;
  OutFrontierDevT out_dev_frontier;
  InFrontierDevT source_dev_frontier;

  AdvanceContextBase(size_t limit, InFrontierDevT in_dev_frontier, OutFrontierDevT out_dev_frontier)
      : limit(limit), in_dev_frontier(in_dev_frontier), out_dev_frontier(out_dev_frontier), source_dev_frontier(in_dev_frontier) {}

  AdvanceContextBase(size_t limit, InFrontierDevT candidates_dev_frontier, OutFrontierDevT out_dev_frontier, InFrontierDevT source_dev_frontier)
      : limit(limit), in_dev_frontier(candidates_dev_frontier), out_dev_frontier(out_dev_frontier), source_dev_frontier(source_dev_frontier) {}

  SYCL_EXTERNAL inline bool needToProcess(const AdvanceContextState& state) const {
    return (state.group_offset * state.coarsening_factor < state.offsets_size);
  }

  SYCL_EXTERNAL inline void completeIteration(AdvanceContextState& state) const { state.group_offset += state.item.get_group_range(0); }

  SYCL_EXTERNAL inline bool check(const AdvanceContextState&, const uint32_t& vertex) const {
    if constexpr (IFW == sygraph::frontier::frontier_view::vertex) {
      if constexpr (Candidates) { return vertex < limit && in_dev_frontier.check(vertex); }
      return vertex < limit && ((Direction == sygraph::operators::direction::push) == in_dev_frontier.check(vertex));
    } else if constexpr (IFW == sygraph::frontier::frontier_view::graph) {
      return vertex < limit;
    } else {
      return false;
    }
  }

  SYCL_EXTERNAL inline bool isValidNeighbor(const AdvanceContextState&, const uint32_t& neighbor) const {
    if constexpr (sygraph::operators::is_pull<Direction>()) {
      if constexpr (IFW == sygraph::frontier::frontier_view::graph) {
        return true;  // graph-view pull: all vertices are valid sources (no frontier filtering)
      } else {
        return source_dev_frontier.check(neighbor);
      }
    } else {
      return true;
    }
  }

  SYCL_EXTERNAL inline void insert(const AdvanceContextState&, const uint32_t& vertex, const uint32_t& neighbor) const {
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
};

template<sygraph::frontier::frontier_view InFW, typename InFrontierT>
inline sygraph::detail::kernel::LaunchConfig
buildAdvanceLaunchConfig(size_t num_elements, const InFrontierT& in, bool pull_advance, int expected_size, size_t coarsening_factor, sycl::queue& q) {
  sygraph::detail::kernel::LaunchConfig config{};
  auto in_dev_frontier = in.getDeviceFrontier();
  if constexpr (InFW == sygraph::frontier::frontier_view::vertex) {
    const size_t bitmap_range = in.getBitmapRange();
    config.local = {bitmap_range * coarsening_factor};
    uint32_t active_size = 0;
    if constexpr (requires { in.computeActiveFrontier(pull_advance); }) {
      config.dependency = in.computeActiveFrontier(pull_advance);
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
    } else if (expected_size == frontier::size::fetch_from_memory) {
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
    config.local = {types::detail::COMPUTE_UNIT_SIZE};
    const size_t requested_global = num_elements;
    config.global = {sygraph::detail::kernel::ensureLocalMultiple(requested_global, config.local[0])};
  } else {
    throw std::runtime_error("Invalid frontier view for compute operation.");
  }

  return config;
}

/**
 * @brief Gathers what an advance kernel needs: queue, device views, element count and launch configuration.
 *
 * Pull runs on the inverse adjacency and visits destinations, so its element count is `destinationCount(graph)`.
 * Without candidates (`Candidates = false`), a vertex-view pull visits the complement of `in`, which only makes sense
 * when sources and destinations share one id space: it throws std::invalid_argument on a rectangular adjacency. With
 * candidates, `in` is the candidates frontier and is visited as it is.
 */
template<sygraph::frontier::frontier_view InFW,
         sygraph::operators::direction Direction,
         bool Candidates = false,
         graph::detail::TraversableConcept GraphT,
         typename InFrontierT,
         typename OutFrontierT>
inline auto prepareAdvanceLaunch(GraphT& graph, const InFrontierT& in, const OutFrontierT& out, int expected_size) {
  constexpr bool pull = sygraph::operators::is_pull<Direction>();
  static_assert(!Candidates || (pull && InFW == sygraph::frontier::frontier_view::vertex),
                "A candidates frontier is only meaningful for a vertex-view pull advance.");
  // Pull visits the vertices outside the frontier, which needs the inverted active frontier only MLB provides.
  static_assert(
      Candidates || !pull || InFW != sygraph::frontier::frontier_view::vertex || requires { in.computeActiveFrontier(true); },
      "Pull advance requires an MLB frontier; the bitmap frontier does not support it.");
  if constexpr (pull && !Candidates && InFW == sygraph::frontier::frontier_view::vertex) {
    if (destinationCount(graph) != graph.getVertexCount()) {
      throw std::invalid_argument("Pull advance on a rectangular adjacency needs a candidates frontier");
    }
  }
  sycl::queue& q = graph.getQueue();
  auto in_dev_frontier = in.getDeviceFrontier();
  auto out_dev_frontier = out.getDeviceFrontier();
  auto graph_dev = graph.getDeviceGraph();
  if constexpr (pull) { graph_dev = graph.getInverseDeviceGraph(); }

  const size_t num_elements = pull ? destinationCount(graph) : graph.getVertexCount();
  const size_t coarsening_factor = types::detail::COMPUTE_UNIT_SIZE / sygraph::detail::device::getSubgroupSize(q);
  const bool invert_frontier = pull && !Candidates;
  auto launch_config = buildAdvanceLaunchConfig<InFW>(num_elements, in, invert_frontier, expected_size, coarsening_factor, q);

  return AdvanceLaunchSetup<decltype(graph_dev), decltype(in_dev_frontier), decltype(out_dev_frontier)>{
      q, num_elements, in_dev_frontier, out_dev_frontier, graph_dev, coarsening_factor, launch_config};
}

template<sygraph::frontier::frontier_view InFW, typename GraphT>
using advance_element_t = std::conditional_t<InFW == sygraph::frontier::frontier_view::vertex, typename GraphT::vertex_t, typename GraphT::edge_t>;

} // namespace detail
} // namespace advance
} // namespace operators
} // namespace sygraph
