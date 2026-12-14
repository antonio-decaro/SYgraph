/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <memory>
#include <type_traits>
#include <sycl/sycl.hpp>

#include <sygraph/frontier/frontier.hpp>
#include <sygraph/frontier/frontier_settings.hpp>
#include <sygraph/graph/graph.hpp>
#include <sygraph/operators/advance/bucketing.hpp>
#include <sygraph/operators/advance/subgroup_mapped.hpp>
#include <sygraph/operators/advance/workgroup_mapped.hpp>
#include <sygraph/operators/advance/workitem_mapped.hpp>
#include <sygraph/operators/config.hpp>
#include <sygraph/sycl/event.hpp>
#include <sygraph/utils/vector.hpp>

namespace sygraph {
namespace operators {

/**
 * @brief The advance operator: visits the edges of a set of vertices and applies a functor to each edge.
 *
 * The functor has the signature `bool(vertex_t src, vertex_t dst, edge_t edge, weight_t weight)` and runs on the
 * device. When it returns true and an output frontier is given, `dst` (push) or `src` (pull) is inserted into the
 * output frontier.
 */
namespace advance {

/**
 * @brief Visits the out-edges of every vertex of the graph, collecting vertices into an output frontier.
 *
 * Calls `functor(src, dst, edge, weight)` for every edge of the graph (push direction). When it returns true, `dst` is
 * inserted into `out`.
 *
 * @tparam Lb The load balancer: `workgroup_mapped` or `bucketing`.
 * @tparam FW The view of the output frontier (`vertex`, or `none` to discard the functor's result).
 * @tparam GraphT The type of the graph.
 * @tparam LambdaT The type of the functor.
 * @tparam T The type of the elements in the frontier.
 * @tparam FrontierType The type of the frontier.
 *
 * @param graph The graph to be processed.
 * @param out The output frontier where the results will be stored.
 * @param functor The functor applied to each edge: `bool(src, dst, edge, weight)`.
 *
 * @return A sygraph::Event representing the processing event.
 *
 * @throws std::runtime_error If the load balancer is not implemented.
 */
template<sygraph::operators::load_balancer Lb,
         frontier::frontier_view FW,
         typename GraphT,
         typename LambdaT,
         typename T,
         frontier::frontier_type FrontierType>
sygraph::Event vertices(GraphT& graph, sygraph::frontier::Frontier<T, FrontierType>& out, LambdaT&& functor) {
  auto in = sygraph::frontier::Frontier<bool, sygraph::frontier::frontier_type::none>{};
  if constexpr (Lb == sygraph::operators::load_balancer::workgroup_mapped || Lb == sygraph::operators::load_balancer::automatic) {
    return sygraph::operators::advance::detail::workgroup_mapped::
        launchBitmapKernel<sygraph::frontier::frontier_view::graph, FW, sygraph::operators::direction::push, T>(
            graph, in, out, std::forward<LambdaT>(functor), sygraph::frontier::size::fetch_from_memory);
  } else if constexpr (Lb == sygraph::operators::load_balancer::bucketing) {
    return sygraph::operators::advance::detail::bucketing::
        launchBitmapKernel<sygraph::frontier::frontier_view::graph, FW, sygraph::operators::direction::push, T>(
            graph, in, out, std::forward<LambdaT>(functor), sygraph::frontier::size::fetch_from_memory);
  } else {
    throw std::runtime_error("Load balancer not implemented");
  }
}

/**
 * @brief Visits the out-edges of every vertex of the graph.
 *
 * Calls `functor(src, dst, edge, weight)` for every edge of the graph (push direction). The functor's result is
 * discarded, so it typically updates per-vertex arrays.
 *
 * @code
 * // In-degree of every vertex.
 * advance::vertices<load_balancer::workgroup_mapped>(G, [=](auto src, auto dst, auto edge, auto weight) {
 *   sygraph::sync::atomicFetchAdd(in_degree + dst, 1u);
 *   return false;
 * }).waitAndThrow();
 * @endcode
 *
 * @tparam Lb The load balancer: `workgroup_mapped` or `bucketing`.
 * @tparam GraphT The type of the graph.
 * @tparam LambdaT The type of the functor.
 *
 * @param graph The graph whose edges will be processed.
 * @param functor The functor applied to each edge: `bool(src, dst, edge, weight)`.
 *
 * @return An event representing the completion of the operation.
 */
template<sygraph::operators::load_balancer Lb, typename GraphT, typename LambdaT>
sygraph::Event vertices(GraphT& graph, LambdaT&& functor) {
  auto out = sygraph::frontier::Frontier<void, sygraph::frontier::frontier_type::none>{};
  return vertices<Lb, sygraph::frontier::frontier_view::none>(graph, out, std::forward<LambdaT>(functor));
}

namespace detail {

/**
 * @brief Launches the advance kernel of the load balancer `Lb`.
 */
template<sygraph::operators::direction Direction,
         sygraph::operators::load_balancer Lb,
         frontier::frontier_view InView,
         frontier::frontier_view OutView,
         typename T,
         typename GraphT,
         typename InFrontierT,
         typename OutFrontierT,
         typename LambdaT>
sygraph::Event dispatch(GraphT& graph, InFrontierT& in, OutFrontierT& out, LambdaT&& functor, frontier::size::frontier_size_t expected_size) {
  using sygraph::operators::load_balancer;
  static_assert(OutView != frontier::frontier_view::vertex || frontier::ElementFrontierDevice<std::remove_cvref_t<decltype(out.getDeviceFrontier())>>,
                "The output frontier's device view must provide insert(v) and check(v).");
  constexpr bool vertex_list_push = !sygraph::operators::is_pull<Direction>() && InView == frontier::frontier_view::vertex
                                    && VertexListFrontier<InFrontierT>;

  if constexpr (Lb == load_balancer::workitem_mapped || Lb == load_balancer::subgroup_mapped) {
    static_assert(vertex_list_push, "workitem_mapped and subgroup_mapped support push advances over a sparse frontier only.");
    if constexpr (Lb == load_balancer::workitem_mapped) {
      return workitem_mapped::launch<InView, OutView>(graph, in, out, std::forward<LambdaT>(functor), expected_size);
    } else {
      return subgroup_mapped::launch<InView, OutView>(graph, in, out, std::forward<LambdaT>(functor), expected_size);
    }
  } else if constexpr (Lb == load_balancer::workgroup_mapped) {
    return workgroup_mapped::launchBitmapKernel<InView, OutView, Direction, T>(graph, in, out, std::forward<LambdaT>(functor), expected_size);
  } else if constexpr (Lb == load_balancer::bucketing) {
    static_assert(!VertexListFrontier<InFrontierT>, "bucketing does not support sparse input frontiers.");
    return bucketing::launchBitmapKernel<InView, OutView, Direction, T>(graph, in, out, std::forward<LambdaT>(functor), expected_size);
  } else if constexpr (Lb == load_balancer::automatic) {
    if constexpr (vertex_list_push) {
      const double average_degree = static_cast<double>(graph.getEdgeCount()) / static_cast<double>(std::max<size_t>(1, graph.getVertexCount()));
      if (average_degree < sygraph::operators::automatic_degree_threshold) {
        return subgroup_mapped::launch<InView, OutView>(graph, in, out, std::forward<LambdaT>(functor), expected_size);
      }
    }
    return workgroup_mapped::launchBitmapKernel<InView, OutView, Direction, T>(graph, in, out, std::forward<LambdaT>(functor), expected_size);
  } else {
    throw std::runtime_error("Load balancer not implemented");
  }
}

} // namespace detail

/**
 * @brief Visits the edges of the vertices in a frontier, collecting vertices into an output frontier.
 *
 * - push: for every vertex in `in`, calls `functor(src, dst, edge, weight)` on each out-edge; `dst` is inserted into
 *   `out` when the functor returns true.
 * - pull / pull_all: for every vertex `src` not in `in`, calls `functor(src, dst, edge, weight)` on each in-edge whose
 *   source `dst` is in `in`; `src` is inserted into `out` when the functor returns true. With `pull`, `src` stops
 *   scanning after the first success. Requires an `mlb` input frontier, and the inverse graph of directed graphs.
 *
 * With `InView = frontier_view::graph`, every vertex is processed and `in` is ignored.
 *
 * @code
 * advance::frontier<direction::push, load_balancer::workgroup_mapped, frontier_view::vertex, frontier_view::vertex>(
 *     G, in, out, [=](auto src, auto dst, auto edge, auto weight) -> bool {
 *       vertex_t expected = unvisited;
 *       return sygraph::sync::cas(level + dst, expected, iter + 1);
 *     }).waitAndThrow();
 * @endcode
 *
 * @tparam Direction The traversal direction (`push`, `pull`, or `pull_all`). Only honored by the `workgroup_mapped` and
 *                   `bucketing` load balancers; `workitem_mapped` always performs a push advance.
 * @tparam Lb The type of load balancer to use. Must be one of the values from
 *            `sygraph::operators::load_balancer`.
 * @tparam InView The type of the input frontier view.
 * @tparam OutView The type of the output frontier view.
 * @tparam GraphT The type of the graph.
 * @tparam LambdaT The type of the functor to apply to each element in the frontier.
 * @tparam T The type of the elements in the frontier.
 * @tparam InType The input frontier's implementation.
 * @tparam OutType The output frontier's implementation. It may differ from `InType`: e.g. a push advance can read a
 *                 `sparse` frontier and write into an `mlb` one.
 *
 * @param graph The graph to process.
 * @param in The input frontier.
 * @param out The output frontier.
 * @param functor The functor applied to each edge: `bool(src, dst, edge, weight)`.
 * @param expected_size The expected number of active elements in the input frontier. If not provided, it is set to
 *                      `frontier::size::fetch_from_memory` (-1), meaning that the actual size is fetched from memory. If it is
 *                      set to `frontier::size::infer_from_device` (0), the size is unknown and all the GPU processing units are used.
 *
 * @return A `sygraph::Event` representing the completion of the frontier processing.
 *
 * @throws std::runtime_error If the specified load balancer is not implemented.
 */
template<sygraph::operators::direction Direction,
         sygraph::operators::load_balancer Lb,
         frontier::frontier_view InView,
         frontier::frontier_view OutView,
         typename GraphT,
         typename LambdaT,
         typename T,
         frontier::frontier_type InType,
         frontier::frontier_type OutType>
sygraph::Event frontier(GraphT& graph,
                        sygraph::frontier::Frontier<T, InType>& in,
                        sygraph::frontier::Frontier<T, OutType>& out,
                        LambdaT&& functor,
                        frontier::size::frontier_size_t expected_size = sygraph::frontier::size::fetch_from_memory) {
  return detail::dispatch<Direction, Lb, InView, OutView, T>(graph, in, out, std::forward<LambdaT>(functor), expected_size);
}

/**
 * @brief Push advance over a frontier, collecting vertices into an output frontier.
 *
 * Same as the overload with an explicit `Direction`, with `Direction = direction::push`.
 */
template<sygraph::operators::load_balancer Lb,
         frontier::frontier_view InView,
         frontier::frontier_view OutView,
         typename GraphT,
         typename LambdaT,
         typename T,
         frontier::frontier_type InType,
         frontier::frontier_type OutType>
sygraph::Event frontier(GraphT& graph,
                        sygraph::frontier::Frontier<T, InType>& in,
                        sygraph::frontier::Frontier<T, OutType>& out,
                        LambdaT&& functor,
                        frontier::size::frontier_size_t expected_size = sygraph::frontier::size::fetch_from_memory) {
  return detail::dispatch<sygraph::operators::direction::push, Lb, InView, OutView, T>(
      graph, in, out, std::forward<LambdaT>(functor), expected_size);
}

/**
 * @brief Visits the edges of the vertices in a frontier, without an output frontier.
 *
 * Same traversal as the overload with an output frontier; the functor's result is discarded.
 *
 * @tparam Direction The traversal direction (`push`, `pull`, or `pull_all`). Only honored by the `workgroup_mapped` and
 *                   `bucketing` load balancers; `workitem_mapped` always performs a push advance.
 * @tparam Lb The load balancer type to be used.
 * @tparam InView The input view type of the frontier.
 * @tparam GraphT The type of the graph.
 * @tparam LambdaT The type of the functor to be applied.
 * @tparam T The type of elements in the input frontier.
 * @tparam FrontierType The type of the input frontier.
 *
 * @param graph The graph to be processed.
 * @param in The input frontier to be processed.
 * @param functor The functor applied to each edge: `bool(src, dst, edge, weight)`.
 * @param expected_size The expected number of active elements in the input frontier. If not provided, it is set to
 * `frontier::size::fetch_from_memory` (-1), meaning that the actual size is fetched from memory. If it is set to
 * `frontier::size::infer_from_device` (0), the size is unknown and all the GPU processing units are used.
 *
 * @return An event representing the completion of the frontier processing.
 */
template<sygraph::operators::direction Direction,
         sygraph::operators::load_balancer Lb,
         frontier::frontier_view InView,
         typename GraphT,
         typename LambdaT,
         typename T,
         frontier::frontier_type FrontierType>
sygraph::Event frontier(GraphT& graph,
                        sygraph::frontier::Frontier<T, FrontierType>& in,
                        LambdaT&& functor,
                        frontier::size::frontier_size_t expected_size = sygraph::frontier::size::fetch_from_memory) {
  auto out = sygraph::frontier::Frontier<void, sygraph::frontier::frontier_type::none>{};
  return frontier<Direction, Lb, InView, sygraph::frontier::frontier_view::none>(graph, in, out, std::forward<LambdaT>(functor), expected_size);
}

/**
 * @brief Push advance over a frontier, without an output frontier.
 *
 * Same as the overload with an explicit `Direction`, with `Direction = direction::push`.
 */
template<sygraph::operators::load_balancer Lb,
         frontier::frontier_view InView,
         typename GraphT,
         typename LambdaT,
         typename T,
         frontier::frontier_type FrontierType>
sygraph::Event frontier(GraphT& graph,
                        sygraph::frontier::Frontier<T, FrontierType>& in,
                        LambdaT&& functor,
                        frontier::size::frontier_size_t expected_size = sygraph::frontier::size::fetch_from_memory) {
  auto out = sygraph::frontier::Frontier<void, sygraph::frontier::frontier_type::none>{};
  return frontier<sygraph::operators::direction::push, Lb, InView, sygraph::frontier::frontier_view::none>(
      graph, in, out, std::forward<LambdaT>(functor), expected_size);
}

} // namespace advance
} // namespace operators
} // namespace sygraph
