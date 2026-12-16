/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <sycl/sycl.hpp>

#include <sygraph/frontier/frontier.hpp>
#include <sygraph/graph/graph.hpp>
#include <sygraph/operators/filter/filter_impl.hpp>
#include <sygraph/sycl/event.hpp>

namespace sygraph {
namespace operators {

/**
 * @brief The filter operator: selects the elements of a frontier with a predicate `bool(vertex_t v)`.
 *
 * external() and split() read any frontier type and write any frontier type, e.g. a sparse frontier into an MLB one.
 * inplace() removes elements, so it needs an `mlb` frontier.
 *
 * Over an MLB input, the launch lists the input's active words and reads their count, which blocks. Over a sparse
 * input, the kernel reads the list's size on the device, and clearing sparse outputs does not block either: with an
 * in-order queue the call returns without waiting.
 */
namespace filter {

/**
 * @brief Removes from a frontier the elements for which the functor returns true.
 *
 * Every element of the frontier for which `functor(element)` returns true is REMOVED from the frontier; the others are
 * kept. Note that this is the opposite of external(), which keeps the elements for which the functor returns true.
 *
 * @code
 * filter::inplace(G, frontier, [=](auto v) { return visited[v]; }).waitAndThrow();
 * @endcode
 *
 * @tparam GraphT The type of the graph, which must satisfy the GraphConcept.
 * @tparam T The type of the elements in the frontier.
 * @tparam FrontierType The type of the frontier: `mlb` (sparse frontiers cannot remove elements).
 * @tparam LambdaT The type of the functor to be applied.
 *
 * @param graph The graph on which the filter operation is to be performed.
 * @param frontier The frontier containing the elements to be filtered.
 * @param functor The functor to be applied for the filter operation; returning true removes the element.
 *
 * @return An Event object representing the status of the filter operation.
 */
template<graph::detail::GraphConcept GraphT, typename T, sygraph::frontier::frontier_type FrontierType, typename LambdaT>
sygraph::Event inplace(GraphT& graph, const sygraph::frontier::Frontier<T, FrontierType>& frontier, LambdaT&& functor) {
  static_assert(FrontierType != sygraph::frontier::frontier_type::sparse, "filter::inplace: sparse frontiers cannot remove elements");
  return sygraph::operators::filter::detail::launchInplace(graph, frontier, functor);
}

/**
 * @brief Copies into the output frontier the elements of the input frontier for which the functor returns true.
 *
 * The output frontier is cleared first, then every element of the input frontier for which `functor(element)` returns
 * true is inserted into it. The input frontier is not modified. The two frontiers may have different types.
 *
 * @code
 * // Keep the vertices of a sparse frontier that are not visited yet, in an MLB frontier.
 * filter::external(G, sparse_in, mlb_out, [=](auto v) { return !visited[v]; }).waitAndThrow();
 * @endcode
 *
 * @tparam GraphT The type of the graph.
 * @tparam T The type of the elements in the frontiers.
 * @tparam InType The type of the input frontier.
 * @tparam OutType The type of the output frontier.
 * @tparam LambdaT The type of the functor used for filtering.
 *
 * @param graph The graph on which the filter operation is performed.
 * @param in The input frontier containing elements to be filtered.
 * @param out The output frontier where the filtered elements will be stored. It must not be `in`.
 * @param functor The functor used to determine if an element should be included in the output frontier.
 *
 * @return An event representing the status of the filter operation.
 */
template<typename GraphT, typename T, sygraph::frontier::frontier_type InType, sygraph::frontier::frontier_type OutType, typename LambdaT>
sygraph::Event
external(GraphT& graph, const sygraph::frontier::Frontier<T, InType>& in, sygraph::frontier::Frontier<T, OutType>& out, LambdaT&& functor) {
  return sygraph::operators::filter::detail::launchExternal(graph, in, out, functor);
}

/**
 * @brief Partitions the input frontier: the elements for which the functor returns true go to `out_true`, the others
 * to `out_false`.
 *
 * Both outputs are cleared first. The input frontier is not modified. The three frontiers may have different types,
 * but the outputs must be distinct from each other and from the input.
 *
 * @code
 * // Delta-stepping: move the vertices of the next bucket out of the far pile.
 * filter::split(G, far, near, far_next, [=](auto v) { return distances[v] < threshold; }).waitAndThrow();
 * @endcode
 *
 * @tparam GraphT The type of the graph.
 * @tparam T The type of the elements in the frontiers.
 * @tparam InType The type of the input frontier.
 * @tparam TrueType The type of the frontier that receives the elements for which the functor returns true.
 * @tparam FalseType The type of the frontier that receives the other elements.
 * @tparam LambdaT The type of the functor: `bool(vertex_t v)`.
 *
 * @param graph The graph on which the filter operation is performed.
 * @param in The input frontier.
 * @param out_true Receives the elements for which the functor returns true.
 * @param out_false Receives the elements for which the functor returns false.
 * @param functor The predicate.
 *
 * @return An event representing the status of the filter operation.
 */
template<typename GraphT,
         typename T,
         sygraph::frontier::frontier_type InType,
         sygraph::frontier::frontier_type TrueType,
         sygraph::frontier::frontier_type FalseType,
         typename LambdaT>
sygraph::Event split(GraphT& graph,
                     const sygraph::frontier::Frontier<T, InType>& in,
                     sygraph::frontier::Frontier<T, TrueType>& out_true,
                     sygraph::frontier::Frontier<T, FalseType>& out_false,
                     LambdaT&& functor) {
  return sygraph::operators::filter::detail::launchSplit(graph, in, out_true, out_false, functor);
}

} // namespace filter
} // namespace operators
} // namespace sygraph