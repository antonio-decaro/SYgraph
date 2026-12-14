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
 * @file transfer.hpp
 * @brief Element transfers between frontiers of any two types, e.g. from a sparse frontier into an MLB one and back.
 *
 * Each function walks the elements of `src` in one kernel and calls the device `insert` (or `remove`) of `dst` on each:
 * a sparse source walks its list, a bitmap-based source (mlb, bitmap) walks its level-0 words. For two frontiers of
 * the same bitmap type, `dst.merge(src)` is faster, as it combines whole words.
 */

namespace sygraph {
namespace frontier {

namespace detail {

/// @brief Calls `fn(element)` on the device for every element of `src`, in one kernel.
template<typename T, frontier_type SrcType, typename FnT>
sygraph::Event forEachElement(sycl::queue& q, const Frontier<T, SrcType>& src, FnT fn) {
  auto src_dev = src.getDeviceFrontier();
  const size_t local_size = sygraph::config::getWorkGroupSize(q);
  const size_t global_size = local_size * sygraph::detail::device::getNumComputeUnits(q);

  auto e = q.parallel_for(sycl::nd_range<1>{global_size, local_size}, [=](sycl::nd_item<1> item) {
    const size_t gid = item.get_global_linear_id();
    if constexpr (requires { src_dev.getVertexList(); }) {
      // Sparse source: its list holds every element once.
      const auto& list = src_dev.getVertexList();
      const uint32_t listed = list.size();
      for (size_t i = gid; i < listed; i += global_size) { fn(list[static_cast<uint32_t>(i)]); }
    } else {
      // Bitmap-based source: every set bit of the level-0 words.
      const size_t words = src_dev.getBitmapSize();
      const size_t range = src_dev.getBitmapRange();
      for (size_t w = gid; w < words; w += global_size) {
        auto bits = src_dev.getData()[w];
        while (bits != 0) {
          const auto bit = sycl::ctz(bits);
          fn(static_cast<T>(w * range + bit));
          bits &= bits - 1;
        }
      }
    }
  });
#ifdef ENABLE_PROFILING
  sygraph::Profiler::addEvent(e, "frontierTransfer");
#endif
  return {e};
}

} // namespace detail

/**
 * @brief Inserts every element of `src` into `dst` (`dst ∪= src`). Non-blocking.
 *
 * `src` is not modified. Both frontiers must cover the same element range.
 */
template<typename T, frontier_type DstType, frontier_type SrcType>
sygraph::Event insertAll(sycl::queue& q, Frontier<T, DstType>& dst, const Frontier<T, SrcType>& src) {
  auto dst_dev = dst.getDeviceFrontier();
  return detail::forEachElement(q, src, [=](T v) { dst_dev.insert(v); });
}

/**
 * @brief Removes every element of `src` from `dst` (`dst \= src`). Non-blocking.
 *
 * `dst` must support removal (mlb, bitmap; not sparse). `src` is not modified.
 */
template<typename T, frontier_type DstType, frontier_type SrcType>
sygraph::Event removeAll(sycl::queue& q, Frontier<T, DstType>& dst, const Frontier<T, SrcType>& src) {
  static_assert(DstType != frontier_type::sparse, "removeAll: sparse frontiers do not support removal");
  auto dst_dev = dst.getDeviceFrontier();
  return detail::forEachElement(q, src, [=](T v) { dst_dev.remove(v); });
}

} // namespace frontier
} // namespace sygraph
