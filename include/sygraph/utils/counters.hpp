/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#ifdef SYGRAPH_ENABLE_COUNTERS
#include <algorithm>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#include <sygraph/utils/memory.hpp>
#endif

namespace sygraph {

/**
 * @brief What the work counters count, per work-item.
 *
 * Counted only when `SYGRAPH_ENABLE_COUNTERS` is defined (CMake option `SYGRAPH_ENABLE_COUNTERS=ON`).
 */
enum class counter : uint32_t {
  vertices,       ///< Frontier vertices whose edges the work-item's group expanded, counted on the vertex's owner.
  edges,          ///< Edges the work-item processed (functor calls).
  inserts,        ///< Functor calls that returned true, i.e. inserts into the output frontier.
  global_atomics, ///< Device-scope atomics: bitmap fetch-ors and list-counter reservations.
  local_atomics,  ///< Work-group-scope atomics on local memory (insert staging).
  flushes,        ///< Insert-stage flushes, counted on the group leader.
  count           ///< Number of counters.
};

#ifdef SYGRAPH_ENABLE_COUNTERS
/// @brief Whether the work counters are compiled in.
inline constexpr bool counters_enabled = true;

/**
 * @brief Device view of the work counters of one kernel launch: one row of `counter::count` values per work-item.
 *
 * Each work-item adds only to its own row, so no atomics are needed. Trivially copyable: capture it by value.
 */
class CounterDevice {
public:
  CounterDevice() = default;
  CounterDevice(uint32_t* data, size_t items) : _data(data), _items(items) {}

  /// @brief Adds `value` to counter `c` of `item`.
  SYCL_EXTERNAL inline void add(const sycl::nd_item<1>& item, counter c, uint32_t value = 1) const {
    if (_data == nullptr) { return; }
    _data[static_cast<size_t>(c) * _items + item.get_global_linear_id()] += value;
  }

private:
  uint32_t* _data = nullptr;
  size_t _items = 0;
};

/**
 * @brief Collects per-work-item counters of instrumented kernels and summarises them per work-item, sub-group and
 * work-group.
 *
 * Usage, around a kernel launch:
 * 1. the operator calls begin() and passes the returned view to its kernel, which calls CounterDevice::add();
 * 2. the caller waits for the kernel and calls record(), which downloads the counters and keeps one Snapshot;
 * 3. at the end, writeJson() writes every snapshot.
 *
 * Only the last begin() is recorded: call record() after each kernel of interest.
 */
class Counters {
public:
  /// Counters of one kernel launch, summarised.
  struct Snapshot {
    std::string label;
    size_t iteration = 0;
    size_t global_size = 0;
    size_t local_size = 0;
    size_t subgroup_size = 0;
    /// Per counter: one total per work-group.
    std::vector<std::vector<uint64_t>> per_group;
    /// Per counter: one total per sub-group, then per work-item, each sorted, sampled at `quantile_count` points.
    std::vector<std::vector<uint32_t>> subgroup_quantiles;
    std::vector<std::vector<uint32_t>> item_quantiles;
    /// Work-groups shown in full (the busiest and a median one, by edges): per counter, one value per work-item.
    std::vector<size_t> detail_groups;
    std::vector<std::vector<std::vector<uint32_t>>> detail; // [group][counter][work-item]
  };

  static constexpr size_t quantile_count = 65;

  /// @brief Allocates (or reuses) and zeroes the counters of a launch of `global_size` work-items. Blocking.
  static CounterDevice begin(sycl::queue& q, size_t global_size, size_t local_size) {
    auto& s = state();
    const size_t needed = global_size * static_cast<size_t>(counter::count);
    if (s.queue != nullptr && (s.capacity < needed || s.queue != &q)) { release(); }
    if (s.data == nullptr) {
      s.data = memory::detail::memoryAlloc<uint32_t, memory::space::device>(needed, q);
      s.capacity = needed;
      s.queue = &q;
    }
    q.fill(s.data, 0U, needed).wait();
    s.global_size = global_size;
    s.local_size = local_size;
    s.subgroup_size = q.get_device().get_info<sycl::info::device::sub_group_sizes>()[0];
    return {s.data, global_size};
  }

  /// @brief Downloads the counters of the last begin() and keeps a summary. Blocking.
  static void record(const std::string& label, size_t iteration) {
    auto& s = state();
    if (s.data == nullptr || s.global_size == 0) { return; }
    const size_t n = s.global_size;
    constexpr size_t num = static_cast<size_t>(counter::count);
    std::vector<uint32_t> host(n * num);
    s.queue->copy(s.data, host.data(), host.size()).wait();

    Snapshot snap;
    snap.label = label;
    snap.iteration = iteration;
    snap.global_size = n;
    snap.local_size = s.local_size;
    snap.subgroup_size = std::min(s.subgroup_size, s.local_size);
    const size_t groups = n / s.local_size;
    const size_t subgroups = n / snap.subgroup_size;

    snap.per_group.assign(num, std::vector<uint64_t>(groups, 0));
    for (size_t c = 0; c < num; c++) {
      const uint32_t* row = host.data() + c * n;
      for (size_t i = 0; i < n; i++) { snap.per_group[c][i / s.local_size] += row[i]; }

      std::vector<uint32_t> items(row, row + n);
      snap.item_quantiles.push_back(quantiles(items));
      std::vector<uint32_t> sgs(subgroups, 0);
      for (size_t i = 0; i < n; i++) { sgs[i / snap.subgroup_size] += row[i]; }
      snap.subgroup_quantiles.push_back(quantiles(sgs));
    }

    // The busiest work-group and the median of the work-groups that processed edges.
    const auto& edges = snap.per_group[static_cast<size_t>(counter::edges)];
    std::vector<size_t> order(groups);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return edges[a] > edges[b]; });
    const size_t busy = static_cast<size_t>(std::count_if(edges.begin(), edges.end(), [](uint64_t e) { return e > 0; }));
    if (groups > 0) { snap.detail_groups.push_back(order[0]); }
    if (busy > 2) { snap.detail_groups.push_back(order[busy / 2]); }
    for (size_t g : snap.detail_groups) {
      std::vector<std::vector<uint32_t>> rows;
      for (size_t c = 0; c < num; c++) {
        const uint32_t* row = host.data() + c * n + g * s.local_size;
        rows.emplace_back(row, row + s.local_size);
      }
      snap.detail.push_back(std::move(rows));
    }
    s.snapshots.push_back(std::move(snap));
  }

  /// @brief Writes every snapshot to `path` as JSON.
  static void writeJson(const std::string& path) {
    static const char* names[] = {"vertices", "edges", "inserts", "global_atomics", "local_atomics", "flushes"};
    static_assert(sizeof(names) / sizeof(names[0]) == static_cast<size_t>(counter::count));
    std::ofstream out(path);
    out << "{\"counters\":[";
    for (size_t c = 0; c < std::size(names); c++) { out << (c ? "," : "") << '"' << names[c] << '"'; }
    out << "],\"snapshots\":[";
    const auto& snaps = state().snapshots;
    for (size_t k = 0; k < snaps.size(); k++) {
      const auto& s = snaps[k];
      out << (k ? ",\n" : "\n") << "{\"label\":\"" << s.label << "\",\"iteration\":" << s.iteration << ",\"global_size\":" << s.global_size
          << ",\"local_size\":" << s.local_size << ",\"subgroup_size\":" << s.subgroup_size;
      out << ",\"per_group\":";
      writeArray2(out, s.per_group);
      out << ",\"subgroup_quantiles\":";
      writeArray2(out, s.subgroup_quantiles);
      out << ",\"item_quantiles\":";
      writeArray2(out, s.item_quantiles);
      out << ",\"detail_groups\":";
      writeArray(out, s.detail_groups);
      out << ",\"detail\":[";
      for (size_t g = 0; g < s.detail.size(); g++) {
        out << (g ? "," : "");
        writeArray2(out, s.detail[g]);
      }
      out << "]}";
    }
    out << "\n]}\n";
  }

  /// @brief Frees the device buffer and forgets the snapshots. Call before the queue is destroyed.
  static void clear() {
    release();
    state().snapshots.clear();
  }

private:
  struct State {
    sycl::queue* queue = nullptr;
    uint32_t* data = nullptr;
    size_t capacity = 0;
    size_t global_size = 0;
    size_t local_size = 0;
    size_t subgroup_size = 0;
    std::vector<Snapshot> snapshots;
  };

  static State& state() {
    static State s;
    return s;
  }

  static void release() {
    auto& s = state();
    if (s.data != nullptr) { memory::detail::releaseUSM(s.data, *s.queue); }
    s.data = nullptr;
    s.capacity = 0;
    s.queue = nullptr;
  }

  static std::vector<uint32_t> quantiles(std::vector<uint32_t> values) {
    std::sort(values.begin(), values.end());
    std::vector<uint32_t> q(quantile_count, 0);
    if (values.empty()) { return q; }
    for (size_t i = 0; i < quantile_count; i++) { q[i] = values[(values.size() - 1) * i / (quantile_count - 1)]; }
    return q;
  }

  template<typename T>
  static void writeArray(std::ofstream& out, const std::vector<T>& values) {
    out << '[';
    for (size_t i = 0; i < values.size(); i++) { out << (i ? "," : "") << values[i]; }
    out << ']';
  }

  template<typename T>
  static void writeArray2(std::ofstream& out, const std::vector<std::vector<T>>& rows) {
    out << '[';
    for (size_t i = 0; i < rows.size(); i++) {
      out << (i ? "," : "");
      writeArray(out, rows[i]);
    }
    out << ']';
  }
};

#else
inline constexpr bool counters_enabled = false;

/// @brief Disabled counters: every call compiles to nothing.
class CounterDevice {
public:
  SYCL_EXTERNAL inline void add(const sycl::nd_item<1>&, counter, uint32_t = 1) const {}
};

#endif

namespace detail {

/// @brief Counters for a launch of `global_size` work-items: a live view when counters are enabled, a no-op otherwise.
inline CounterDevice beginCounters([[maybe_unused]] sycl::queue& q, [[maybe_unused]] size_t global_size, [[maybe_unused]] size_t local_size) {
#ifdef SYGRAPH_ENABLE_COUNTERS
  return Counters::begin(q, global_size, local_size);
#else
  return {};
#endif
}

} // namespace detail
} // namespace sygraph
