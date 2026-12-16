/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <sycl/sycl.hpp>

#include <sygraph/frontier/frontier_settings.hpp>
#include <sygraph/graph/graph.hpp>
#include <sygraph/operators/advance/common.hpp>
#include <sygraph/sycl/event.hpp>
#include <sygraph/utils/counters.hpp>

namespace sygraph {
namespace operators {
namespace advance {
namespace detail {
namespace workitem_mapped {

/**
 * @brief Push advance in which each work-item visits every out-edge of one vertex of the input frontier's vertex list.
 *
 * The simplest mapping: no scans and no barriers, but a high-degree vertex keeps one work-item busy for all its edges,
 * so it only suits graphs whose degrees are small and even.
 */
template<sygraph::frontier::frontier_view InFW,
         sygraph::frontier::frontier_view OutFW,
         graph::detail::TraversableConcept GraphT,
         typename InFrontierT,
         typename OutFrontierT,
         typename LambdaT>
sygraph::Event launch(GraphT& graph, const InFrontierT& in, const OutFrontierT& out, LambdaT&& functor, int expected_size) {
  static_assert(InFW == sygraph::frontier::frontier_view::vertex, "workitem_mapped advance requires a vertex input frontier.");
  static_assert(VertexListFrontier<InFrontierT>, "workitem_mapped advance requires a sparse input frontier.");

  sycl::queue& q = graph.getQueue();
  const auto config = buildVertexListLaunchConfig(in, expected_size, q);
  auto graph_dev = graph.getDeviceGraph();
  auto in_dev = in.getDeviceFrontier();
  auto out_dev = out.getDeviceFrontier();
  const size_t num_nodes = graph.getVertexCount();

  using vertex_t = typename decltype(graph_dev)::vertex_t;
  using edge_t = typename decltype(graph_dev)::edge_t;

  const CounterDevice counters = sygraph::Counters::begin(q, config.global[0], config.local[0], "advance::workitem_mapped");

  auto e = q.submit([&](sycl::handler& cgh) {
    cgh.depends_on(config.dependency);
    cgh.parallel_for(sycl::nd_range<1>{config.global, config.local}, [=, functor = std::forward<LambdaT>(functor)](sycl::nd_item<1> item) {
      const auto& list = in_dev.getVertexList();
      const uint32_t listed = list.size();
      const size_t stride = item.get_global_range(0);
      for (size_t i = item.get_global_linear_id(); i < listed; i += stride) {
        const vertex_t vertex = static_cast<vertex_t>(list[static_cast<uint32_t>(i)]);
        if (vertex >= num_nodes) { continue; }
        counters.add(item, counter::vertices);
        const edge_t first = graph_dev.getFirstEdge(vertex);
        const edge_t last = first + static_cast<edge_t>(graph_dev.getDegree(vertex));
        for (edge_t edge = first; edge < last; ++edge) {
          const vertex_t neighbor = graph_dev.getDestinationVertex(edge);
          counters.add(item, counter::edges);
          if (functor(vertex, neighbor, edge, graph_dev.getEdgeWeight(edge))) {
            if constexpr (OutFW == sygraph::frontier::frontier_view::vertex) {
              counters.addInsert(item, out_dev, neighbor);
              out_dev.insert(neighbor);
            }
          }
        }
      }
    });
  });
  return {e};
}

} // namespace workitem_mapped
} // namespace detail
} // namespace advance
} // namespace operators
} // namespace sygraph
