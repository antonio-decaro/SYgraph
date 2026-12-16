/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <string>
#include <string_view>

#include <sycl/sycl.hpp>
#include <sygraph/sycl/event.hpp>

#ifdef ENABLE_PROFILING
#include <iostream>
#include <unordered_map>
#include <vector>
#endif

namespace sygraph {

#ifdef ENABLE_PROFILING
/// @brief Whether the profiler is compiled in (`ENABLE_PROFILING`).
inline constexpr bool profiling_enabled = true;

namespace detail {

inline std::unordered_map<std::string, std::vector<sygraph::Event>>& events() {
  static auto* profiler_events = new std::unordered_map<std::string, std::vector<sygraph::Event>>();
  return *profiler_events;
}

inline size_t& numVisitedEdges() {
  static auto* visited_edges = new size_t(0);
  return *visited_edges;
}

} // namespace detail

/**
 * @brief Collects the kernel events of a run and reports their execution times.
 *
 * Active only when `ENABLE_PROFILING` is defined (CMake option `SYGRAPH_ENABLE_PROFILING=ON`). Operators and
 * algorithms then record their kernels automatically. The events' queue must be created with
 * `sycl::property::queue::enable_profiling()`. Otherwise every member does nothing, so calls need no `#ifdef`; guard
 * only work done just to build an argument with `if constexpr (sygraph::profiling_enabled)`.
 *
 * @note Call clear() before the program exits: the recorded events must be released while the SYCL runtime is alive.
 */
class Profiler {
public:
  /**
   * @brief Records an event under a tag. Events with the same tag are summed in the report.
   * @param event The event to record.
   * @param tag The group the event belongs to; "default" if empty.
   */
  static void addEvent(sygraph::Event event, std::string_view tag = "") {
    std::string key{tag.empty() ? std::string_view{"default"} : tag};
    detail::events()[key].push_back(event);
  }

  /// @brief Records an event under the tag `prefix` followed by `index`, e.g. one tag per frontier level.
  static void addEvent(sygraph::Event event, std::string_view prefix, size_t index) { addEvent(event, std::string(prefix) + std::to_string(index)); }

  /// @brief Adds to the number of edges visited, used to compute the throughput in MTEPS.
  static void addVisitedEdges(size_t visited_edges) { detail::numVisitedEdges() += visited_edges; }

  /// @brief Releases the recorded events and resets the visited-edge count.
  static void clear() {
    auto empty_events = std::unordered_map<std::string, std::vector<sygraph::Event>>();
    detail::events().swap(empty_events);
    detail::numVisitedEdges() = 0;
  }

  /**
   * @brief Prints the total time of every tag, the total GPU time and the edge throughput to `std::cout`.
   * @param detailed If true, also prints the time of every recorded event.
   */
  static void print(bool detailed = false) {
    double total_ms = 0.0;
    for (auto& [tag, events] : detail::events()) {
      double milliseconds = 0.0;
      size_t i = 0;
      std::cout << " Kernel [" << tag << " x " << events.size() << "] ";
      for (auto& event : events) {
        double event_time = static_cast<double>(event.get_profiling_info<sycl::info::event_profiling::command_end>()
                                                - event.get_profiling_info<sycl::info::event_profiling::command_start>())
                            / 1e6;
        if (detailed) { std::cout << "(" << i++ << ") " << event_time << " ms "; }
        milliseconds += event_time;
      }
      if (detailed) { std::cout << "| "; }
      std::cout << "Time: " << milliseconds << " ms" << std::endl;
      total_ms += milliseconds;
    }
    std::cout << "Total GPU Time: " << total_ms << " ms" << std::endl;
    double mteps = 0.0;
    if (total_ms > 0.0) { mteps = ((detail::numVisitedEdges() / 1e6) / (total_ms / 1e3)); }
    std::cout << "Total Edge-Througput (MTEPS): " << mteps << " MTEPS" << std::endl;
  }
};

#else
inline constexpr bool profiling_enabled = false;

/// @brief Disabled profiler: every call does nothing.
class Profiler {
public:
  template<typename EventT>
  static void addEvent(const EventT&, std::string_view = "") {}
  template<typename EventT>
  static void addEvent(const EventT&, std::string_view, size_t) {}
  static void addVisitedEdges(size_t) {}
  static void clear() {}
  static void print(bool = false) {}
};
#endif

} // namespace sygraph
