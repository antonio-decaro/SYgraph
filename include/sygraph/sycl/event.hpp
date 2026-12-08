/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <sycl/sycl.hpp>

namespace sygraph {


/**
 * @class Event
 * @brief A wrapper class for sycl::event providing additional functionality.
 *
 * Every operator returns an Event. Operators run asynchronously: wait on the event before reading the results or
 * reusing the frontiers the operator writes.
 */
class Event : public sycl::event {
public:
  Event() = default;
  Event(const sycl::event& e) : sycl::event(e) {}
  Event(const Event& e) : sycl::event(e) {}
  Event(Event&& e) : sycl::event(e) {}
  Event& operator=(const Event& e) {
    sycl::event::operator=(e);
    return *this;
  }
  Event& operator=(Event&& e) {
    sycl::event::operator=(e);
    return *this;
  }
  ~Event() = default;

  /// @brief Blocks until the command associated with the event completes.
  void wait() { sycl::event::wait(); }

  /// @brief Blocks until the command completes, then rethrows any asynchronous SYCL exception it raised.
  void waitAndThrow() { sycl::event::wait_and_throw(); }

  /**
   * @brief Returns the device execution time of the command, in milliseconds.
   *
   * The command must have completed, and its queue must have been created with
   * `sycl::property::queue::enable_profiling()`; otherwise the SYCL runtime throws.
   *
   * @return The time between the start and the end of the command, in milliseconds.
   */
  float getRuntime() const {
    auto start = sycl::event::get_profiling_info<sycl::info::event_profiling::command_start>();
    auto end = sycl::event::get_profiling_info<sycl::info::event_profiling::command_end>();
    return static_cast<float>(end - start) / 1e6f; // Convert to milliseconds
  }
};

} // namespace sygraph