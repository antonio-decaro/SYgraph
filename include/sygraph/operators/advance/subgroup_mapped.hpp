/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <sycl/sycl.hpp>

#include <sygraph/frontier/frontier_settings.hpp>
#include <sygraph/graph/graph.hpp>
#include <sygraph/operators/advance/common.hpp>
#include <sygraph/operators/advance/workgroup_mapped.hpp>
#include <sygraph/sycl/event.hpp>
#include <sygraph/utils/counters.hpp>

namespace sygraph {
namespace operators {
namespace advance {
namespace detail {
namespace subgroup_mapped {

/**
 * @brief Push advance in which each sub-group takes one vertex per work-item from the input frontier's vertex list.
 *
 * The sub-group scans its vertices' degrees and spreads their edges over its work-items. Unlike `workgroup_mapped`, it
 * needs no work-group barriers and searches a sub-group-sized prefix sum, which suits low-degree graphs (road networks,
 * meshes), where a vertex has only a few edges.
 */
template<sygraph::frontier::frontier_view InFW,
         sygraph::frontier::frontier_view OutFW,
         graph::detail::GraphConcept GraphT,
         typename InFrontierT,
         typename OutFrontierT,
         typename LambdaT>
sygraph::Event launch(GraphT& graph, const InFrontierT& in, const OutFrontierT& out, LambdaT&& functor, int expected_size) {
  static_assert(InFW == sygraph::frontier::frontier_view::vertex, "subgroup_mapped advance requires a vertex input frontier.");
  static_assert(VertexListFrontier<InFrontierT>, "subgroup_mapped advance requires a sparse input frontier.");

  sycl::queue& q = graph.getQueue();
  const auto config = buildVertexListLaunchConfig(in, expected_size, q);
  auto graph_dev = graph.getDeviceGraph();
  auto in_dev = in.getDeviceFrontier();
  auto out_dev = out.getDeviceFrontier();
  const size_t num_nodes = graph.getVertexCount();

  using vertex_t = typename decltype(graph_dev)::vertex_t;
  using edge_t = typename decltype(graph_dev)::edge_t;

  const CounterDevice counters = sygraph::detail::beginCounters(q, config.global[0], config.local[0]);
  [[maybe_unused]] constexpr bool sparse_out = VertexListFrontier<OutFrontierT>;

  auto e = q.submit([&](sycl::handler& cgh) {
    cgh.depends_on(config.dependency);
    sycl::local_accessor<vertex_t, 1> vertices{config.local, cgh};
    sycl::local_accessor<edge_t, 1> start_edges{config.local, cgh};
    sycl::local_accessor<uint32_t, 1> scan_ends{config.local, cgh};

    cgh.parallel_for(sycl::nd_range<1>{config.global, config.local}, [=, functor = std::forward<LambdaT>(functor)](sycl::nd_item<1> item) {
      const auto sg = item.get_sub_group();
      const uint32_t sg_size = sg.get_local_linear_range();
      const uint32_t sg_lid = sg.get_local_linear_id();
      // This sub-group's slice of the local arrays.
      const uint32_t base = sg.get_group_linear_id() * sg.get_max_local_range()[0];
      // Sub-groups take consecutive tiles of `sg_max` list entries, striding over the whole grid.
      const size_t sg_max = sg.get_max_local_range()[0];
      const size_t sg_index = item.get_group_linear_id() * sg.get_group_linear_range() + sg.get_group_linear_id();
      const size_t stride = item.get_group_range(0) * sg.get_group_linear_range() * sg_max;

      const auto& list = in_dev.getVertexList();
      const uint32_t listed = list.size();

      // The tile bounds are the same for the whole sub-group, so its barriers are reached uniformly.
      for (size_t tile = sg_index * sg_max; tile < listed; tile += stride) {
        const size_t i = tile + sg_lid;
        vertex_t vertex = i < listed ? static_cast<vertex_t>(list[static_cast<uint32_t>(i)]) : vertex_t{0};
        const bool active = i < listed && vertex < num_nodes;
        const uint32_t degree = active ? static_cast<uint32_t>(graph_dev.getDegree(vertex)) : 0U;
        if (active) { counters.add(item, counter::vertices); }
        const uint32_t inclusive_end = sycl::inclusive_scan_over_group(sg, degree, sycl::plus<uint32_t>());
        const uint32_t total_edges = sycl::group_broadcast(sg, inclusive_end, sg_size - 1);

        vertices[base + sg_lid] = vertex;
        start_edges[base + sg_lid] = active ? graph_dev.getFirstEdge(vertex) : edge_t{0};
        scan_ends[base + sg_lid] = inclusive_end;
        sycl::group_barrier(sg);

        for (uint32_t edge_rank = sg_lid; edge_rank < total_edges; edge_rank += sg_size) {
          const uint32_t slot = workgroupMappedUpperBound(&scan_ends[base], sg_size, edge_rank);
          const uint32_t slot_begin = slot == 0 ? 0U : scan_ends[base + slot - 1];
          const edge_t edge = start_edges[base + slot] + static_cast<edge_t>(edge_rank - slot_begin);
          const vertex_t source = vertices[base + slot];
          const vertex_t neighbor = graph_dev.getDestinationVertex(edge);
          counters.add(item, counter::edges);
          if (functor(source, neighbor, edge, graph_dev.getEdgeWeight(edge))) {
            if constexpr (OutFW == sygraph::frontier::frontier_view::vertex) {
              counters.add(item, counter::inserts);
              // Estimated device atomics, as in workgroup_mapped: none if the bit is already set.
              if constexpr (sygraph::counters_enabled) {
                if (!out_dev.check(neighbor)) { counters.add(item, counter::global_atomics, sparse_out ? 2U : 1U); }
              }
              out_dev.insert(neighbor);
            }
          }
        }
        sycl::group_barrier(sg);
      }
    });
  });
  return {e};
}

} // namespace subgroup_mapped
} // namespace detail
} // namespace advance
} // namespace operators
} // namespace sygraph
