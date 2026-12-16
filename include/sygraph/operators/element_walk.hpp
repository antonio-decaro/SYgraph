/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <sygraph/utils/config.hpp>
#include <sygraph/utils/device.hpp>
#include <sygraph/utils/kernel.hpp>
#include <sygraph/utils/profiler.hpp>

/**
 * @file element_walk.hpp
 * @brief Visits every element of a frontier once, whatever its type. Shared by the filter and compute operators.
 *
 * - Bitmap-based frontiers (mlb): one work-group per active level-0 word, one work-item per bit. The launch first lists
 *   the active words and reads their count, which blocks.
 * - Sparse frontiers: a fixed grid that strides over the vertex list. The kernel reads the list's size on the device,
 *   so the launch does not block.
 */

namespace sygraph {
namespace operators {
namespace detail {

/// @brief Satisfied by the device view of a frontier that lists its elements (sparse frontiers).
template<typename DeviceFrontierT>
concept ListedDeviceFrontier = requires(const DeviceFrontierT& f) { f.getVertexList(); };

/**
 * @brief Returns the launch configuration that walkElements() expects for `frontier`.
 *
 * @param q The queue the kernel will be submitted to.
 * @param frontier The frontier to walk.
 * @param op The name of the operator, for the profiler.
 */
template<typename FrontierT>
sygraph::detail::kernel::LaunchConfig walkConfig(sycl::queue& q, const FrontierT& frontier, const char* op) {
  sygraph::detail::kernel::LaunchConfig config{};
  using device_frontier_t = std::decay_t<decltype(frontier.getDeviceFrontier())>;
  if constexpr (ListedDeviceFrontier<device_frontier_t>) {
    const size_t local_size = sygraph::config::getWorkGroupSize(q);
    config.local = {local_size};
    config.global = {local_size * sygraph::detail::device::getNumComputeUnits(q)};
  } else {
    config.dependency = frontier.computeActiveFrontier();
    config.dependency.wait_and_throw();
    uint32_t active_words = 0;
    auto copy_e = q.copy(frontier.getDeviceFrontier().getOffsetsSize(), &active_words, 1);
    copy_e.wait();
    sygraph::Profiler::addEvent(copy_e, op);
    const size_t range = frontier.getBitmapRange();
    config.local = {range};
    config.global = {sygraph::detail::kernel::ensureLocalMultiple(static_cast<size_t>(active_words) * range, range)};
  }
  return config;
}

/**
 * @brief Calls `fn(element)` for the elements of `frontier` that this work-item owns, in a kernel launched with
 * walkConfig(). Each element is visited by exactly one work-item.
 *
 * @param item The work-item.
 * @param frontier The device view of the frontier.
 * @param num_elems The number of possible elements (the vertex count): bits past it are ignored.
 * @param fn Called as `fn(element)`.
 */
template<typename DeviceFrontierT, typename FnT>
SYCL_EXTERNAL inline void walkElements(const sycl::nd_item<1>& item, const DeviceFrontierT& frontier, size_t num_elems, FnT&& fn) {
  if constexpr (ListedDeviceFrontier<DeviceFrontierT>) {
    const auto& list = frontier.getVertexList();
    const uint32_t listed = list.size();
    const size_t stride = item.get_global_range(0);
    for (size_t i = item.get_global_linear_id(); i < listed; i += stride) { fn(list[static_cast<uint32_t>(i)]); }
  } else {
    const size_t element
        = static_cast<size_t>(frontier.getOffsets()[item.get_group_linear_id()]) * frontier.getBitmapRange() + item.get_local_linear_id();
    if (element < num_elems && frontier.check(element)) { fn(element); }
  }
}

} // namespace detail
} // namespace operators
} // namespace sygraph
