/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <memory>
#include <sycl/sycl.hpp>

#include <sygraph/frontier/frontier.hpp>
#include <sygraph/frontier/frontier_settings.hpp>
#include <sygraph/graph/graph.hpp>
#include <sygraph/operators/advance/workitem_mapped.hpp>
#include <sygraph/operators/config.hpp>
#include <sygraph/sycl/event.hpp>
#include <sygraph/utils/vector.hpp>

#include <sygraph/operators/for/impl_for.hpp>

namespace sygraph {
namespace operators {

/**
 * @brief The compute operator: applies a function, or a reduction, to every element of a frontier.
 *
 * Both functions need an `mlb` frontier and `frontier_view::vertex`.
 */
namespace compute {

/**
 * @brief Satisfied by the SYCL function objects that compute::reduce() accepts: `sycl::plus<R>`,
 * `sycl::multiplies<R>`, `sycl::minimum<R>` and `sycl::maximum<R>`.
 */
template<typename T, typename R>
concept ReducerT = std::same_as<T, sycl::plus<R>> || std::same_as<T, sycl::multiplies<R>> || std::same_as<T, sycl::minimum<R>>
                   || std::same_as<T, sycl::maximum<R>>;


/**
 * @brief Calls a functor once for every element of a frontier.
 *
 * @code
 * compute::execute<frontier_view::vertex>(G, frontier, [=](auto v) { removed[v] = 1; }).waitAndThrow();
 * @endcode
 *
 * @tparam FW The frontier view. Only `frontier_view::vertex` is supported.
 * @tparam GraphT The type of the graph, which must satisfy TraversableConcept.
 * @tparam T The type of the elements in the frontier.
 * @tparam FrontierType The type of the frontier.
 * @tparam LambdaT The type of the functor to be executed.
 *
 * @param graph The graph on which the computation is to be performed.
 * @param frontier The frontier containing the elements to be processed.
 * @param functor The functor to call for each element: `void(vertex_t v)`.
 * @param expected_size Only `frontier::size::fetch_from_memory` (the default) is supported.
 *
 * @return An Event object representing the execution of the functor.
 * @throws std::runtime_error If `FW` is not `frontier_view::vertex` or `expected_size` has another value.
 */
template<frontier::frontier_view FW, graph::detail::TraversableConcept GraphT, typename T, typename LambdaT, frontier::frontier_type FT>
sygraph::Event execute(GraphT& graph,
                       const sygraph::frontier::Frontier<T, FT>& frontier,
                       LambdaT&& functor,
                       frontier::size::frontier_size_t expected_size = frontier::size::fetch_from_memory) {
  return sygraph::operators::compute::detail::launchBitmapKernel<FW>(graph, frontier, std::forward<LambdaT>(functor), expected_size);
}

/**
 * @brief Reduces values over a graph and its frontier using a specified reduction operator.
 *
 * Calls `function(v, acc)` for every element `v` of the frontier, where `acc` is a SYCL reducer: contribute to the
 * result with `acc.combine(x)`, or `acc += x` for `sycl::plus`.
 *
 * @code
 * size_t edges = 0;
 * compute::reduce<frontier_view::vertex, sycl::plus<size_t>>(
 *     G, frontier, edges, [=](auto v, auto& acc) { acc += g.getDegree(v); }).waitAndThrow();
 * @endcode
 *
 * @tparam FW The frontier view. Only `frontier_view::vertex` is supported.
 * @tparam ReductionOperator The reduction: `sycl::plus<R>`, `sycl::multiplies<R>`, `sycl::minimum<R>` or `sycl::maximum<R>`.
 * @tparam GraphT The type of the graph, which must satisfy TraversableConcept.
 * @tparam T The type of the elements in the frontier.
 * @tparam R The type of the accumulator.
 * @tparam FT The type of the frontier.
 * @tparam LambdaT The type of the function to be executed for reduction.
 *
 * @param graph The graph on which the reduction is to be performed.
 * @param frontier The frontier containing the elements to be processed.
 * @param accumulator The accumulator to store the reduced result. Its initial value takes part in the reduction, and
 *                    it holds the result when the function returns.
 * @param function The function to call for each element: `void(vertex_t v, auto& acc)`.
 * @param expected_size Only `frontier::size::fetch_from_memory` (the default) is supported.
 *
 * @return An Event object representing the execution of the reduction operation.
 */
template<frontier::frontier_view FW,
         typename ReductionOperator,
         graph::detail::TraversableConcept GraphT,
         typename T,
         typename R,
         frontier::frontier_type FT,
         typename LambdaT>
  requires ReducerT<ReductionOperator, R>
sygraph::Event reduce(GraphT& graph,
                      const sygraph::frontier::Frontier<T, FT>& frontier,
                      R& accumulator,
                      LambdaT&& function,
                      frontier::size::frontier_size_t expected_size = frontier::size::fetch_from_memory) {
  return sygraph::operators::compute::detail::launchBitmapReduce<FW, ReductionOperator>(
      graph, frontier, accumulator, std::forward<LambdaT>(function), expected_size);
}

} // namespace compute
} // namespace operators
} // namespace sygraph