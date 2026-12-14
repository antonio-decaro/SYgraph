/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <limits>
#include <type_traits>
#include <utility>

#include <sycl/sycl.hpp>

#include <sygraph/operators/advance/common.hpp>
#include <sygraph/operators/advance/insert_stage.hpp>
#include <sygraph/operators/config.hpp>
#include <sygraph/sycl/event.hpp>
#include <sygraph/utils/counters.hpp>

namespace sygraph {
namespace operators {

namespace advance {

namespace detail {

template<typename T>
SYCL_EXTERNAL inline uint32_t workgroupMappedUpperBound(const T* values, uint32_t n, T value) {
  uint32_t left = 0;
  uint32_t right = n;
  while (left < right) {
    const uint32_t mid = left + ((right - left) >> 1);
    if (values[mid] <= value) {
      left = mid + 1;
    } else {
      right = mid;
    }
  }
  return left;
}

template<sygraph::frontier::frontier_view IFW,
         sygraph::frontier::frontier_view OFW,
         sygraph::operators::direction Direction,
         typename InFrontierDevT,
         typename OutFrontierDevT,
         typename VertexT>
struct WorkgroupMappedContext : AdvanceContextBase<IFW, OFW, Direction, InFrontierDevT, OutFrontierDevT, VertexT> {
  using Base = AdvanceContextBase<IFW, OFW, Direction, InFrontierDevT, OutFrontierDevT, VertexT>;
  using Base::Base;

  SYCL_EXTERNAL inline AdvanceContextState init(sycl::nd_item<1>& item) const {
    if constexpr (IFW == sygraph::frontier::frontier_view::vertex && requires { this->in_dev_frontier.getVertexList(); }) {
      // Sparse frontier: one work-item per listed element.
      return {
          item.get_group_linear_id(),
          static_cast<uint16_t>(item.get_local_range(0)),
          this->in_dev_frontier.getVertexList().size(),
          item,
      };
    } else if constexpr (IFW == sygraph::frontier::frontier_view::vertex) {
      return {
          item.get_group_linear_id(),
          static_cast<uint16_t>(item.get_local_range(0) / this->in_dev_frontier.getBitmapRange()),
          this->in_dev_frontier.getOffsetsSize()[0],
          item,
      };
    } else if constexpr (IFW == sygraph::frontier::frontier_view::graph) {
      return {
          item.get_group_linear_id(),
          static_cast<uint16_t>(item.get_local_range(0)),
          static_cast<uint32_t>(this->limit),
          item,
      };
    } else {
      return {0, 0, 0, item};
    }
  }

  SYCL_EXTERNAL inline size_t getAssignedElement(const AdvanceContextState& state) const {
    if constexpr (IFW == sygraph::frontier::frontier_view::vertex && requires { this->in_dev_frontier.getVertexList(); }) {
      const uint32_t slot = static_cast<uint32_t>((state.group_offset * state.coarsening_factor) + state.item.get_local_linear_id());
      if (slot >= state.offsets_size) { return this->limit; }
      return static_cast<size_t>(this->in_dev_frontier.getVertexList()[slot]);
    } else if constexpr (IFW == sygraph::frontier::frontier_view::vertex) {
      const uint16_t bitmap_range = this->in_dev_frontier.getBitmapRange();
      const uint32_t actual_id_offset = (state.group_offset * state.coarsening_factor) + (state.item.get_local_linear_id() / bitmap_range);
      if (actual_id_offset >= state.offsets_size) { return this->limit; }
      const int* bitmap_offsets = this->in_dev_frontier.getOffsets();
      const auto assigned_vertex = (bitmap_offsets[actual_id_offset] * bitmap_range) + (state.item.get_local_linear_id() % bitmap_range);
      return assigned_vertex;
    } else if constexpr (IFW == sygraph::frontier::frontier_view::graph) {
      return (state.group_offset * state.coarsening_factor) + state.item.get_local_linear_id();
    } else {
      return this->limit;
    }
  }
};

template<sygraph::frontier::frontier_view InFW,
         sygraph::frontier::frontier_view OutFW,
         sygraph::operators::direction Direction,
         typename T,
         typename ContextT,
         graph::detail::DeviceGraphConcept GraphDevT,
         typename LambdaT>
// Work-distribution kernel that maps bitmap entries to the most suitable execution granularity.
struct WorkgroupMappedBitmapKernel {
  using vertex_t = typename GraphDevT::vertex_t;
  using edge_t = typename GraphDevT::edge_t;
  using out_frontier_dev_t = std::remove_cvref_t<decltype(std::declval<ContextT>().out_dev_frontier)>;
  /// Whether this kernel can stage its inserts in local memory (push into a sparse vertex frontier, see InsertStage).
  static constexpr bool can_stage = OutFW == sygraph::frontier::frontier_view::vertex && !sygraph::operators::is_pull<Direction>()
                                    && StageableFrontier<out_frontier_dev_t>;
  using stage_t = std::conditional_t<can_stage, InsertStage<out_frontier_dev_t>, NoInsertStage>;
  /// Marks a slot whose vertex is not in the frontier.
  static constexpr vertex_t no_vertex = std::numeric_limits<vertex_t>::max();

  // Entry point invoked by the SYCL runtime for each work-item.
  void operator()(sycl::nd_item<1> item) const {
    static_assert(InFW != sygraph::frontier::frontier_view::none, "Workgroup-mapped advance requires an input frontier.");

    const size_t lid = item.get_local_linear_id();
    const auto wgroup = item.get_group();
    const size_t wgroup_size = wgroup.get_local_range(0);

    auto state = context.init(item);
    if constexpr (can_stage) {
      if (staged) { stage.reset(item); }
    }

    while (context.needToProcess(state)) {
      const vertex_t assigned_vertex = static_cast<vertex_t>(context.getAssignedElement(state));
      const bool vertex_active = context.check(state, assigned_vertex);
      const uint32_t degree = vertex_active ? static_cast<uint32_t>(graph_dev.getDegree(assigned_vertex)) : 0U;
      if (vertex_active) { counters.add(item, counter::vertices); }

      vertices[lid] = vertex_active ? assigned_vertex : no_vertex;
      start_edges[lid] = vertex_active ? graph_dev.getFirstEdge(assigned_vertex) : edge_t{0};

      const uint32_t inclusive_end = sycl::inclusive_scan_over_group(wgroup, degree, sycl::plus<uint32_t>());
      const uint32_t exclusive_begin = inclusive_end - degree;

      scan_begins[lid] = exclusive_begin;
      scan_ends[lid] = inclusive_end;
      source_done[lid] = 0;
      sycl::group_barrier(wgroup);
      // The last lane's inclusive prefix sum is the total number of edges assigned to the work-group.
      const uint32_t total_edges = scan_ends[wgroup_size - 1];

      for (uint32_t edge_rank = static_cast<uint32_t>(lid); edge_rank < total_edges; edge_rank += static_cast<uint32_t>(wgroup_size)) {
        const uint32_t slot = workgroupMappedUpperBound(&scan_ends[0], static_cast<uint32_t>(wgroup_size), edge_rank);
        if (slot >= wgroup_size) { continue; }
        if (shouldShortCircuitSlot(slot)) { continue; }

        const vertex_t source = vertices[slot];
        if (source == no_vertex) { continue; }

        const uint32_t local_edge_offset = edge_rank - scan_begins[slot];
        const edge_t edge = start_edges[slot] + static_cast<edge_t>(local_edge_offset);
        if (edge >= graph_dev.getEdgeCount()) { continue; }

        const auto weight = graph_dev.getEdgeWeight(edge);
        const auto neighbor = graph_dev.getDestinationVertex(edge);
        counters.add(item, counter::edges);
        processEdge(state, source, neighbor, edge, weight, slot);
      }

      sycl::group_barrier(wgroup);
      if constexpr (can_stage) {
        if (staged && stage.shouldFlush()) { stage.flush(item, context.out_dev_frontier, counters); }
      }
      context.completeIteration(state);
    }

    if constexpr (can_stage) {
      if (staged) { stage.flush(item, context.out_dev_frontier, counters); }
    }
  }

  const ContextT context;
  const GraphDevT graph_dev;
  const sycl::local_accessor<vertex_t, 1> vertices;
  const sycl::local_accessor<edge_t, 1> start_edges;
  const sycl::local_accessor<uint32_t, 1> scan_begins;
  const sycl::local_accessor<uint32_t, 1> scan_ends;
  const sycl::local_accessor<uint32_t, 1> source_done;
  const stage_t stage;
  const bool staged; ///< Whether inserts go through `stage` (its table fits in local memory).
  const CounterDevice counters; ///< Work counters; a no-op unless SYGRAPH_ENABLE_COUNTERS is defined.
  const LambdaT functor;

  SYCL_EXTERNAL inline bool shouldShortCircuitSlot(const uint32_t slot) const {
    if constexpr (sygraph::operators::is_short_circuit<Direction>()) {
      sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group> slot_done(source_done[slot]);
      return slot_done.load() != 0;
    } else {
      return false;
    }
  }

  template<typename WeightT>
  SYCL_EXTERNAL inline bool processEdge(const AdvanceContextState& state,
                                        const vertex_t source,
                                        const vertex_t neighbor,
                                        const edge_t edge,
                                        const WeightT& weight,
                                        const uint32_t slot) const {
    if (!context.isValidNeighbor(state, neighbor)) { return false; }
    if (!functor(source, neighbor, edge, weight)) { return false; }
    insertNeighbor(state, source, neighbor);
    if constexpr (sygraph::operators::is_short_circuit<Direction>()) {
      sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group> slot_done(source_done[slot]);
      slot_done.store(1);
    }
    return true;
  }

  /// Inserts the result of a successful functor call: through the stage when staging, directly otherwise.
  SYCL_EXTERNAL inline void insertNeighbor(const AdvanceContextState& state, const vertex_t source, const vertex_t neighbor) const {
    if constexpr (OutFW != sygraph::frontier::frontier_view::vertex) {
      return;
    } else {
      counters.add(state.item, counter::inserts);
      if constexpr (can_stage) {
        if (staged) {
          stage.insert(context.out_dev_frontier, static_cast<uint32_t>(neighbor), state.item, counters);
          return;
        }
      }
      if constexpr (sygraph::counters_enabled) {
        // Estimate the device atomics of a direct insert: none if the bit is already set (the insert reads it first),
        // else one fetch-or on the bitmap word, plus one on the list counter when a sparse frontier lists the vertex.
        const vertex_t target = sygraph::operators::is_pull<Direction>() ? source : neighbor;
        if (!context.out_dev_frontier.check(target)) { counters.add(state.item, counter::global_atomics, StageableFrontier<out_frontier_dev_t> ? 2U : 1U); }
      }
      context.insert(state, source, neighbor);
    }
  }
};

namespace workgroup_mapped {

template<sygraph::frontier::frontier_view InFW,
         sygraph::frontier::frontier_view OutFW,
         sygraph::operators::direction Direction,
         typename T,
         graph::detail::GraphConcept GraphT,
         typename InFrontierT,
         typename OutFrontierT,
         typename LambdaT>
// Launch the mapped advance kernel for the requested frontier/configuration.
sygraph::Event launchBitmapKernel(GraphT& graph, const InFrontierT& in, const OutFrontierT& out, LambdaT&& functor, int expected_size) {
  auto launch = prepareAdvanceLaunch<InFW, Direction>(graph, in, out, expected_size);
  const sycl::range<1>& local_range = launch.launch_config.local;
  const sycl::range<1>& global_range = launch.launch_config.global;
  const sycl::event& dependency = launch.launch_config.dependency;

  using element_t = advance_element_t<InFW, GraphT>;
  using graph_dev_t = decltype(launch.graph_dev);
  using vertex_t = typename graph_dev_t::vertex_t;
  using edge_t = typename graph_dev_t::edge_t;
  WorkgroupMappedContext<InFW, OutFW, Direction, decltype(launch.in_dev_frontier), decltype(launch.out_dev_frontier), vertex_t> context{
      launch.num_nodes, launch.in_dev_frontier, launch.out_dev_frontier};
  using bitmap_kernel_t = WorkgroupMappedBitmapKernel<InFW, OutFW, Direction, element_t, decltype(context), graph_dev_t, LambdaT>;

  // Stage the inserts when staging is on, the output frontier is sparse and the table fits in local memory next to the
  // kernel's own.
  bool staged = false;
  if constexpr (bitmap_kernel_t::can_stage) {
    using stage_t = typename bitmap_kernel_t::stage_t;
    const size_t kernel_bytes = local_range[0] * (sizeof(vertex_t) + sizeof(edge_t) + 3 * sizeof(uint32_t));
    const size_t available = launch.q.get_device().template get_info<sycl::info::device::local_mem_size>();
    staged = sygraph::config::getInsertStaging() && kernel_bytes + stage_t::local_bytes <= available;
  }

  const CounterDevice counters = sygraph::detail::beginCounters(launch.q, global_range[0], local_range[0]);

  auto e = launch.q.submit([&](sycl::handler& cgh) {
    cgh.depends_on(dependency);
    sycl::local_accessor<vertex_t, 1> vertices{local_range, cgh};
    sycl::local_accessor<edge_t, 1> start_edges{local_range, cgh};
    sycl::local_accessor<uint32_t, 1> scan_begins{local_range, cgh};
    sycl::local_accessor<uint32_t, 1> scan_ends{local_range, cgh};
    sycl::local_accessor<uint32_t, 1> source_done{local_range, cgh};

    auto stage = [&]() {
      if constexpr (bitmap_kernel_t::can_stage) {
        using stage_t = typename bitmap_kernel_t::stage_t;
        // An unused stage still needs accessors: give it one element each.
        const sycl::range<1> slots{staged ? stage_t::capacity : 1};
        return stage_t{sycl::local_accessor<uint32_t, 1>{slots, cgh},
                       sycl::local_accessor<typename stage_t::bitmap_type, 1>{slots, cgh},
                       sycl::local_accessor<uint32_t, 1>{sycl::range<1>{1}, cgh}};
      } else {
        return NoInsertStage{};
      }
    }();

    // Unnamed kernel: its type includes the user functor, so every instantiation gets a distinct name.
    cgh.parallel_for(sycl::nd_range<1>{global_range, local_range},
                     bitmap_kernel_t{context,
                                     launch.graph_dev,
                                     vertices,
                                     start_edges,
                                     scan_begins,
                                     scan_ends,
                                     source_done,
                                     stage,
                                     staged,
                                     counters,
                                     std::forward<LambdaT>(functor)});
  });
  return {e};
}

} // namespace workgroup_mapped
} // namespace detail
} // namespace advance
} // namespace operators
} // namespace sygraph
