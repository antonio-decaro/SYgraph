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

#ifndef CU_SIZE
/// @brief Default work-group size, used until `sygraph::config::setWorkGroupSize` is called.
#define CU_SIZE 512
#endif

namespace sygraph {
/**
 * @brief Runtime settings of the library.
 */
namespace config {
namespace detail {

struct WorkGroupSetting {
  size_t size = CU_SIZE;
  std::optional<sycl::device> checked_device; // last device `size` was validated against
};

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
 * uses it. The default is the `CU_SIZE` macro (512 when not defined).
 *
 * @param size Work-group size. Must not exceed the device's `max_work_group_size` and must be a multiple of its
 * sub-group size.
 * @note Not thread-safe: set it before launching work.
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

} // namespace config
} // namespace sygraph
