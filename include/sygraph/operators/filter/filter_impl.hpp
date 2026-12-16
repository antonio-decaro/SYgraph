/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <sycl/sycl.hpp>

#include <sygraph/frontier/frontier.hpp>
#include <sygraph/frontier/frontier_settings.hpp>
#include <sygraph/graph/graph.hpp>
#include <sygraph/operators/config.hpp>
#include <sygraph/operators/element_walk.hpp>
#include <sygraph/sycl/event.hpp>
#include <sygraph/utils/counters.hpp>

namespace sygraph {
namespace operators {

namespace filter {
namespace detail {

/**
 * @brief Empties an output frontier before a filter fills it.
 *
 * Sparse frontiers are cleared without blocking: the returned event must precede the filter kernel. Other frontiers
 * are cleared before the function returns.
 */
template<typename FrontierT>
sycl::event clearOutput(FrontierT& out) {
  if constexpr (requires { out.clearAsync(); }) {
    return out.clearAsync();
  } else {
    out.clear();
    return {};
  }
}

template<graph::detail::GraphConcept GraphT, typename InFrontierT, typename OutFrontierT, typename LambdaT>
sygraph::Event launchExternal(GraphT& graph, const InFrontierT& in, OutFrontierT& out, LambdaT&& functor) {
  auto& q = graph.getQueue();
  const size_t num_nodes = graph.getVertexCount();

  const sycl::event cleared = clearOutput(out);
  const auto config = operators::detail::walkConfig(q, in, "frontier_size_fetch");

  auto out_dev = out.getDeviceFrontier();
  auto in_dev = in.getDeviceFrontier();

  const CounterDevice counters = sygraph::Counters::begin(q, config.global[0], config.local[0], "filter::external");

  return q.submit([&](sycl::handler& cgh) {
    cgh.depends_on(cleared);
    cgh.parallel_for(sycl::nd_range<1>{config.global, config.local}, [=](sycl::nd_item<1> item) {
      operators::detail::walkElements(item, in_dev, num_nodes, [&](auto element) {
        counters.add(item, counter::vertices);
        if (functor(element)) {
          counters.addInsert(item, out_dev, element);
          out_dev.insert(element);
        }
      });
    });
  });
}

template<graph::detail::GraphConcept GraphT, typename InFrontierT, typename TrueFrontierT, typename FalseFrontierT, typename LambdaT>
sygraph::Event launchSplit(GraphT& graph, const InFrontierT& in, TrueFrontierT& out_true, FalseFrontierT& out_false, LambdaT&& functor) {
  auto& q = graph.getQueue();
  const size_t num_nodes = graph.getVertexCount();

  const sycl::event cleared_true = clearOutput(out_true);
  const sycl::event cleared_false = clearOutput(out_false);
  const auto config = operators::detail::walkConfig(q, in, "frontier_size_fetch");

  auto true_dev = out_true.getDeviceFrontier();
  auto false_dev = out_false.getDeviceFrontier();
  auto in_dev = in.getDeviceFrontier();

  const CounterDevice counters = sygraph::Counters::begin(q, config.global[0], config.local[0], "filter::split");

  return q.submit([&](sycl::handler& cgh) {
    cgh.depends_on({cleared_true, cleared_false});
    cgh.parallel_for(sycl::nd_range<1>{config.global, config.local}, [=](sycl::nd_item<1> item) {
      operators::detail::walkElements(item, in_dev, num_nodes, [&](auto element) {
        counters.add(item, counter::vertices);
        if (functor(element)) {
          counters.addInsert(item, true_dev, element);
          true_dev.insert(element);
        } else {
          counters.addInsert(item, false_dev, element);
          false_dev.insert(element);
        }
      });
    });
  });
}

template<graph::detail::GraphConcept GraphT, typename FrontierT, typename LambdaT>
sygraph::Event launchInplace(GraphT& graph, const FrontierT& frontier, LambdaT&& functor) {
  auto& q = graph.getQueue();
  const size_t num_nodes = graph.getVertexCount();
  const auto config = operators::detail::walkConfig(q, frontier, "frontier_size_fetch");
  auto dev_frontier = frontier.getDeviceFrontier();

  const CounterDevice counters = sygraph::Counters::begin(q, config.global[0], config.local[0], "filter::inplace");

  return q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(sycl::nd_range<1>{config.global, config.local}, [=](sycl::nd_item<1> item) {
      operators::detail::walkElements(item, dev_frontier, num_nodes, [&](auto element) {
        counters.add(item, counter::vertices);
        if (functor(element)) {
          counters.addRemove(item);
          dev_frontier.remove(element);
        }
      });
    });
  });
}

} // namespace detail
} // namespace filter
} // namespace operators
} // namespace sygraph
