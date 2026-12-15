/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include <sycl/sycl.hpp>

#ifdef SYGRAPH_ENABLE_COUNTERS
#include <algorithm>
#include <fstream>
#include <numeric>
#include <optional>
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
  vertices,       ///< Input elements processed: vertices whose edges an advance expanded (on the work-item that owns
                  ///< the vertex), or frontier elements a filter or compute called its functor on.
  edges,          ///< Edges the work-item visited (advances).
  inserts,        ///< Elements inserted into an output frontier: an advance's accepted edges, a filter's kept elements.
  global_atomics, ///< Estimated device-scope atomics of inserts and removals (see CounterDevice::addInsert()).
  removes,        ///< Elements removed from a frontier (in-place filter).
  count           ///< Number of counters.
};

/// @brief Name of counter `c` as written by Counters::writeJson().
inline const char* counterName(counter c) {
  switch (c) {
    case counter::vertices: return "vertices";
    case counter::edges: return "edges";
    case counter::inserts: return "inserts";
    case counter::global_atomics: return "global_atomics";
    case counter::removes: return "removes";
    default: return "unknown";
  }
}

#ifdef SYGRAPH_ENABLE_COUNTERS
/// @brief Whether the work counters are compiled in.
inline constexpr bool counters_enabled = true;

/**
 * @brief Device view of the work counters of one kernel launch: one row of `counter::count` values per work-item.
 *
 * Each work-item adds only to its own entries, so no atomics are needed. Trivially copyable: capture it by value.
 */
class CounterDevice {
public:
  CounterDevice() = default;
  CounterDevice(uint32_t* data, size_t items) : _data(data), _items(items) {}

  /// @brief Adds `value` to counter `c` of `item`.
  SYCL_EXTERNAL inline void add(const sycl::nd_item<1>& item, counter c, uint32_t value = 1) const {
    if (_data == nullptr) { return; }
    _data[(static_cast<size_t>(c) * _items) + item.get_global_linear_id()] += value;
  }

  /**
   * @brief Counts an insert of `element` into `out`. Call it before the insert.
   *
   * Adds one `inserts` and an estimate of the device atomics the insert performs: one fetch-or on a bitmap word, none
   * on frontiers that read the bit first and find it set (MLB, sparse), and one more on the list counter when a sparse
   * frontier lists a new element. Upper MLB levels are not counted.
   */
  template<typename FrontierDevT, typename T>
  SYCL_EXTERNAL inline void addInsert(const sycl::nd_item<1>& item, const FrontierDevT& out, T element) const {
    add(item, counter::inserts);
    if constexpr (requires { out.getVertexList(); }) {
      if (!out.check(element)) { add(item, counter::global_atomics, 2U); }
    } else if constexpr (requires { out.check(0U, element); }) {
      if (!out.check(element)) { add(item, counter::global_atomics); }
    } else {
      add(item, counter::global_atomics);
    }
  }

  /// @brief Counts a removal from a frontier: one `removes` and its device atomic (a fetch-and on the bitmap word).
  SYCL_EXTERNAL inline void addRemove(const sycl::nd_item<1>& item) const {
    add(item, counter::removes);
    add(item, counter::global_atomics);
  }

private:
  uint32_t* _data = nullptr;
  size_t _items = 0;
};

/**
 * @brief Collects the per-work-item counters of the instrumented kernels and summarises them per work-group, and as
 * quantiles per sub-group and work-item.
 *
 * Every advance, filter and compute kernel is instrumented: its launch calls begin(), and its work-items count into
 * the returned view.
 * The counters of a launch are downloaded when the next instrumented kernel is launched, or at flush(), so the caller
 * does not need to wait for the kernel. Algorithms call label() right after a launch to name it and give its
 * iteration; an unlabelled launch keeps the name of its operator.
 *
 * ```cpp
 * auto e = sygraph::operators::advance::frontier<...>(G, in, out, functor);
 * sygraph::Counters::label("push", iter);
 * ...
 * sygraph::Counters::writeJson("counters.json");
 * sygraph::Counters::clear(); // before the queue is destroyed
 * ```
 *
 * When `SYGRAPH_ENABLE_COUNTERS` is not defined, every member does nothing.
 * @note Not thread-safe. Recording waits for each instrumented kernel, which serialises the run.
 */
class Counters {
public:
  /// Counters of one kernel launch, summarised.
  struct Snapshot {
    std::string label;
    std::string op;         ///< The instrumented operator, e.g. `advance::workgroup_mapped`.
    int64_t iteration = -1; ///< Given by label(); -1 if the launch was not labelled.
    size_t launch = 0;      ///< Index of the launch since the last clear().
    size_t global_size = 0;
    size_t local_size = 0;
    size_t subgroup_size = 0;
    std::vector<uint64_t> totals; ///< Per counter: total over every work-item.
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

  /**
   * @brief Starts counting a launch of `global_size` work-items of operator `op`: records the previous launch, then
   * allocates (or reuses) and zeroes the counters. Blocking.
   */
  static CounterDevice begin(const sycl::queue& q, size_t global_size, size_t local_size, const char* op) {
    flush();
    auto& s = state();
    const size_t needed = global_size * static_cast<size_t>(counter::count);
    if (s.data != nullptr && (s.capacity < needed || *s.queue != q)) { release(); }
    if (s.data == nullptr) {
      s.queue = q;
      s.data = memory::detail::memoryAlloc<uint32_t, memory::space::device>(needed, *s.queue);
      s.capacity = needed;
    }
    s.queue->fill(s.data, 0U, needed).wait();
    s.pending = Snapshot{};
    s.pending.op = op;
    s.pending.label = op;
    s.pending.launch = s.launches++;
    s.pending.global_size = global_size;
    s.pending.local_size = local_size;
    s.pending.subgroup_size = std::min(q.get_device().get_info<sycl::info::device::sub_group_sizes>()[0], local_size);
    s.has_pending = true;
    return {s.data, global_size};
  }

  /// @brief Names the last instrumented launch and gives its iteration.
  static void label(std::string_view label, size_t iteration) {
    auto& s = state();
    if (!s.has_pending) { return; }
    s.pending.label = std::string(label);
    s.pending.iteration = static_cast<int64_t>(iteration);
  }

  /// @brief Waits for the last instrumented launch and records its counters. Blocking.
  static void flush() {
    auto& s = state();
    if (!s.has_pending) { return; }
    s.has_pending = false;
    s.queue->wait_and_throw();
    s.snapshots.push_back(summarise(std::move(s.pending), s.data, *s.queue));
  }

  /// @brief The recorded launches, oldest first. Records the last launch first.
  static const std::vector<Snapshot>& snapshots() {
    flush();
    return state().snapshots;
  }

  /// @brief Writes every recorded launch to `path` as JSON. Records the last launch first.
  static void writeJson(const std::string& path) {
    flush();
    std::ofstream out(path);
    out << "{\"counters\":[";
    for (size_t c = 0; c < num_counters; c++) { out << (c ? "," : "") << '"' << counterName(static_cast<counter>(c)) << '"'; }
    out << "],\"snapshots\":[";
    const auto& snaps = state().snapshots;
    for (size_t k = 0; k < snaps.size(); k++) {
      const auto& s = snaps[k];
      out << (k ? ",\n" : "\n") << "{\"label\":\"" << s.label << "\",\"op\":\"" << s.op << "\",\"iteration\":" << s.iteration
          << ",\"launch\":" << s.launch << ",\"global_size\":" << s.global_size << ",\"local_size\":" << s.local_size
          << ",\"subgroup_size\":" << s.subgroup_size;
      out << ",\"totals\":";
      writeArray(out, s.totals);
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

  /// @brief Frees the device buffer and forgets every launch. Call before the queue is destroyed.
  static void clear() {
    auto& s = state();
    if (s.has_pending) { s.queue->wait(); }
    release();
    s.has_pending = false;
    s.launches = 0;
    s.snapshots.clear();
  }

private:
  static constexpr size_t num_counters = static_cast<size_t>(counter::count);

  struct State {
    std::optional<sycl::queue> queue; ///< The queue of the buffer (a copy: operators may pass a temporary).
    uint32_t* data = nullptr;
    size_t capacity = 0;
    size_t launches = 0;
    bool has_pending = false;
    Snapshot pending;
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
    s.queue.reset();
  }

  static Snapshot summarise(Snapshot snap, const uint32_t* data, sycl::queue& q) {
    const size_t n = snap.global_size;
    const size_t local = snap.local_size;
    std::vector<uint32_t> host(n * num_counters);
    q.copy(data, host.data(), host.size()).wait();

    const size_t groups = n / local;
    const size_t subgroups = n / snap.subgroup_size;
    snap.totals.assign(num_counters, 0);
    snap.per_group.assign(num_counters, std::vector<uint64_t>(groups, 0));
    for (size_t c = 0; c < num_counters; c++) {
      const uint32_t* row = host.data() + (c * n);
      std::vector<uint32_t> sgs(subgroups, 0);
      for (size_t i = 0; i < n; i++) {
        snap.totals[c] += row[i];
        snap.per_group[c][i / local] += row[i];
        sgs[i / snap.subgroup_size] += row[i];
      }
      snap.item_quantiles.push_back(quantiles(std::vector<uint32_t>(row, row + n)));
      snap.subgroup_quantiles.push_back(quantiles(std::move(sgs)));
    }

    // The busiest work-group and the median of the work-groups that visited edges.
    const auto& edges = snap.per_group[static_cast<size_t>(counter::edges)];
    std::vector<size_t> order(groups);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return edges[a] > edges[b]; });
    const auto busy = static_cast<size_t>(std::count_if(edges.begin(), edges.end(), [](uint64_t e) { return e > 0; }));
    if (groups > 0) { snap.detail_groups.push_back(order[0]); }
    if (busy > 2) { snap.detail_groups.push_back(order[busy / 2]); }
    for (size_t g : snap.detail_groups) {
      std::vector<std::vector<uint32_t>> rows;
      for (size_t c = 0; c < num_counters; c++) {
        const uint32_t* row = host.data() + (c * n) + (g * local);
        rows.emplace_back(row, row + local);
      }
      snap.detail.push_back(std::move(rows));
    }
    return snap;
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
  template<typename FrontierDevT, typename T>
  SYCL_EXTERNAL inline void addInsert(const sycl::nd_item<1>&, const FrontierDevT&, T) const {}
  SYCL_EXTERNAL inline void addRemove(const sycl::nd_item<1>&) const {}
};

/// @brief Disabled counters: every call does nothing.
class Counters {
public:
  static CounterDevice begin(const sycl::queue&, size_t, size_t, const char*) { return {}; }
  static void label(std::string_view, size_t) {}
  static void flush() {}
  static void writeJson(const std::string&) {}
  static void clear() {}
};

#endif

} // namespace sygraph
