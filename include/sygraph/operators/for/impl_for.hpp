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
#include <sygraph/operators/config.hpp>
#include <sygraph/operators/element_walk.hpp>
#include <sygraph/sycl/event.hpp>
#include <sygraph/utils/counters.hpp>
#include <sygraph/utils/vector.hpp>

namespace sygraph {
namespace operators {

namespace compute {

namespace detail {

template<frontier::frontier_view FW, typename FrontierT>
sygraph::detail::kernel::LaunchConfig buildLaunchConfig(sycl::queue& q, const FrontierT& frontier, int expected_size) {
  if constexpr (FW != sygraph::frontier::frontier_view::vertex) { throw std::runtime_error("Invalid frontier view for compute operation."); }
  if (expected_size != frontier::size::fetch_from_memory) {
    throw std::runtime_error("Invalid expected_size value. Only fetch_from_memory is supported for compute operation.");
  }
  return operators::detail::walkConfig(q, frontier, "frontier_size_fetch");
}

template<frontier::frontier_view FW, graph::detail::GraphConcept GraphT, typename T, frontier::frontier_type FT, typename LambdaT>
sygraph::Event launchKernel(GraphT& graph, const sygraph::frontier::Frontier<T, FT>& frontier, LambdaT&& functor, int expected_size) {
  auto& q = graph.getQueue();
  auto dev_frontier = frontier.getDeviceFrontier();
  const auto config = buildLaunchConfig<FW>(q, frontier, expected_size);
  const size_t num_nodes = graph.getVertexCount();

  const CounterDevice counters = sygraph::Counters::begin(q, config.global[0], config.local[0], "compute::execute");

  return q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(sycl::nd_range<1>{config.global, config.local}, [=](sycl::nd_item<1> item) {
      operators::detail::walkElements(item, dev_frontier, num_nodes, [&](auto element) {
        counters.add(item, counter::vertices);
        functor(element);
      });
    });
  });
}

template<frontier::frontier_view FW,
         typename ReductionOperator,
         graph::detail::GraphConcept GraphT,
         typename T,
         typename R,
         frontier::frontier_type FT,
         typename LambdaT>
sygraph::Event launchReduce(GraphT& graph, const sygraph::frontier::Frontier<T, FT>& frontier, R& accumulator, LambdaT&& functor, int expected_size) {
  auto& q = graph.getQueue();
  auto dev_frontier = frontier.getDeviceFrontier();
  const auto config = buildLaunchConfig<FW>(q, frontier, expected_size);
  const size_t num_nodes = graph.getVertexCount();

  sycl::buffer<R, 1> accumulator_buf(&accumulator, sycl::range<1>(1));
  accumulator_buf.set_final_data(&accumulator);
  accumulator_buf.set_write_back(true);

  const CounterDevice counters = sygraph::Counters::begin(q, config.global[0], config.local[0], "compute::reduce");

  return q.submit([&](sycl::handler& cgh) {
    auto reduction = sycl::reduction<R>(accumulator_buf, cgh, ReductionOperator{});
    cgh.parallel_for(sycl::nd_range<1>{config.global, config.local}, reduction, [=](sycl::nd_item<1> item, auto& acc) {
      operators::detail::walkElements(item, dev_frontier, num_nodes, [&](auto element) {
        counters.add(item, counter::vertices);
        functor(element, acc);
      });
    });
  });
}

} // namespace detail
} // namespace compute
} // namespace operators
} // namespace sygraph
