/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include <sygraph/frontier/frontier.hpp>
#include <sygraph/sycl/event.hpp>
#include <sygraph/utils/config.hpp>
#include <sygraph/utils/device.hpp>
#ifdef ENABLE_PROFILING
#include <sygraph/utils/profiler.hpp>
#endif

/**
 * @file set_operations.hpp
 * @brief Union, intersection and difference of two frontiers of any types, e.g. a sparse frontier and an MLB one.
 *
 * Like the frontiers' member functions of the same names, they modify `dst`, leave `src` unchanged, do not wait, and
 * return an event. When both frontiers have the same type and that type has the member (mlb and bitmap: all three;
 * sparse: merge), the member runs, combining whole bitmap words. Otherwise one kernel walks the elements of a frontier
 * (its list if it is sparse, its level-0 words otherwise) and calls the device `insert`, `check` or `remove` of the
 * other. Sparse frontiers cannot remove elements, so they cannot be the `dst` of intersect() or subtract().
 */

namespace sygraph {
namespace frontier {

namespace detail {

/// @brief Calls `fn(element)` on the device for every element of `frontier`, in one kernel.
template<typename T, frontier_type Type, typename FnT>
sygraph::Event forEachElement(const Frontier<T, Type>& frontier, FnT fn) {
  sycl::queue& q = frontier.getQueue();
  auto dev = frontier.getDeviceFrontier();
  const size_t local_size = sygraph::config::getWorkGroupSize(q);
  const size_t global_size = local_size * sygraph::detail::device::getNumComputeUnits(q);

  auto e = q.parallel_for(sycl::nd_range<1>{global_size, local_size}, [=](sycl::nd_item<1> item) {
    const size_t gid = item.get_global_linear_id();
    if constexpr (requires { dev.getVertexList(); }) {
      // Sparse frontier: its list holds every element once.
      const auto& list = dev.getVertexList();
      const uint32_t listed = list.size();
      for (size_t i = gid; i < listed; i += global_size) { fn(list[static_cast<uint32_t>(i)]); }
    } else {
      // Bitmap-based frontier: every set bit of the level-0 words. A work-item owns each word it reads, so `fn` may
      // remove elements of that same word.
      const size_t words = dev.getBitmapSize();
      const size_t range = dev.getBitmapRange();
      for (size_t w = gid; w < words; w += global_size) {
        auto bits = dev.getData()[w];
        while (bits != 0) {
          const auto bit = sycl::ctz(bits);
          fn(static_cast<T>(w * range + bit));
          bits &= bits - 1;
        }
      }
    }
  });
#ifdef ENABLE_PROFILING
  sygraph::Profiler::addEvent(e, "frontierSetOperation");
#endif
  return {e};
}

} // namespace detail

/// @brief `dst ∪= src`, for frontiers of any two types. Non-blocking.
template<typename T, frontier_type DstType, frontier_type SrcType>
sygraph::Event merge(Frontier<T, DstType>& dst, const Frontier<T, SrcType>& src) {
  if constexpr (DstType == SrcType) {
    return dst.merge(src);
  } else {
    auto dst_dev = dst.getDeviceFrontier();
    return detail::forEachElement(src, [=](T v) { dst_dev.insert(v); });
  }
}

/// @brief `dst ∩= src`, for frontiers of any two types except a sparse `dst`. Non-blocking.
template<typename T, frontier_type DstType, frontier_type SrcType>
sygraph::Event intersect(Frontier<T, DstType>& dst, const Frontier<T, SrcType>& src) {
  static_assert(DstType != frontier_type::sparse, "intersect: sparse frontiers cannot remove elements");
  if constexpr (DstType == SrcType) {
    return dst.intersect(src);
  } else {
    auto dst_dev = dst.getDeviceFrontier();
    auto src_dev = src.getDeviceFrontier();
    return detail::forEachElement(dst, [=](T v) {
      if (!src_dev.check(v)) { dst_dev.remove(v); }
    });
  }
}

/// @brief `dst \= src`, for frontiers of any two types except a sparse `dst`. Non-blocking.
template<typename T, frontier_type DstType, frontier_type SrcType>
sygraph::Event subtract(Frontier<T, DstType>& dst, const Frontier<T, SrcType>& src) {
  static_assert(DstType != frontier_type::sparse, "subtract: sparse frontiers cannot remove elements");
  if constexpr (DstType == SrcType) {
    return dst.subtract(src);
  } else {
    auto dst_dev = dst.getDeviceFrontier();
    return detail::forEachElement(src, [=](T v) { dst_dev.remove(v); });
  }
}

} // namespace frontier
} // namespace sygraph
