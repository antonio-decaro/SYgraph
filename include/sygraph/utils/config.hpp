/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>

namespace sygraph {
/**
 * @brief Runtime settings of the library.
 */
namespace config {

/// @brief Work-group size used until `setWorkGroupSize` is called.
inline constexpr size_t default_work_group_size = 512;

namespace detail {

struct WorkGroupSetting {
  size_t size = default_work_group_size;
  std::optional<sycl::device> checked_device; // last device `size` was validated against
};

inline bool& insertStagingSetting() {
  static bool enabled = true;
  return enabled;
}

inline WorkGroupSetting& workGroupSetting() {
  static WorkGroupSetting setting;
  return setting;
}

inline void checkWorkGroupSize(size_t size, const sycl::device& device) {
  const size_t max_size = device.get_info<sycl::info::device::max_work_group_size>();
  if (size > max_size) {
    throw std::invalid_argument("sygraph: work-group size " + std::to_string(size) + " exceeds the device maximum of " + std::to_string(max_size));
  }
  const size_t subgroup_size = device.get_info<sycl::info::device::sub_group_sizes>()[0];
  if (size % subgroup_size != 0) {
    throw std::invalid_argument("sygraph: work-group size " + std::to_string(size) + " is not a multiple of the sub-group size "
                                + std::to_string(subgroup_size));
  }
}

} // namespace detail

/**
 * @brief Sets the work-group size of the operator and frontier kernels.
 *
 * Applies to every kernel launched after the call. The value is checked against the device the first time a kernel
 * uses it. The default is `default_work_group_size` (512).
 *
 * @param size Work-group size. Must not exceed the device's `max_work_group_size` and must be a multiple of its
 * sub-group size.
 * @note Not thread-safe: set it before launching work.
 *
 * @todo Make the local memory use of `FrontierMLB::computeActiveFrontier` independent of `BITMAP_SIZE`. It stages up
 * to one bitmap word of offsets per work-item, i.e. `work-group size × BITMAP_SIZE × 4` bytes: 65,540 B at the 512/32
 * default, which exceeds the 64 KB per work-group of Intel Arc and AMD GPUs (and NVIDIA's 48 KB without opt-in), and
 * 131 KB with 64-bit bitmaps. Replace the staging buffer with a per-item count, an `exclusive_scan_over_group` and one
 * `fetch_add` per work-group, then benchmark against the current version.
 * @todo In vertex view the advance work-group size is `BITMAP_SIZE × size / sub-group size`, which equals `size` only
 * when `BITMAP_SIZE` matches the sub-group size. Decide whether `size` should be the actual work-group size.
 */
inline void setWorkGroupSize(size_t size) {
  if (size == 0) { throw std::invalid_argument("sygraph: work-group size must be positive"); }
  auto& setting = detail::workGroupSetting();
  setting.size = size;
  setting.checked_device.reset();
}

/**
 * @brief Returns the work-group size to use for kernels submitted to `q`.
 *
 * Validates the value against the queue's device the first time it is used with that device.
 * @throws std::invalid_argument if the device cannot run work-groups of this size.
 */
inline size_t getWorkGroupSize(const sycl::queue& q) {
  auto& setting = detail::workGroupSetting();
  const sycl::device device = q.get_device();
  if (!setting.checked_device || *setting.checked_device != device) {
    detail::checkWorkGroupSize(setting.size, device);
    setting.checked_device = device;
  }
  return setting.size;
}

/**
 * @brief Enables or disables the local-memory staging of inserts into sparse output frontiers (`workgroup_mapped`).
 *
 * On by default. Applies to every advance launched after the call. Turning it off makes each insert go directly to
 * the output frontier, which is useful to measure what staging costs or saves.
 * @note Not thread-safe: set it before launching work.
 */
inline void setInsertStaging(bool enabled) { detail::insertStagingSetting() = enabled; }

/// @brief Returns whether `workgroup_mapped` stages its inserts into sparse output frontiers (see setInsertStaging()).
inline bool getInsertStaging() { return detail::insertStagingSetting(); }

} // namespace config
} // namespace sygraph
