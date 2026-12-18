/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include <sycl/sycl.hpp>

#include <sygraph/frontier/frontier.hpp>
#include <sygraph/graph/concepts.hpp>
#include <sygraph/operators/overlap/common.hpp>
#include <sygraph/operators/overlap/tiers.hpp>
#include <sygraph/sycl/event.hpp>
#include <sygraph/utils/memory.hpp>

namespace sygraph {
namespace operators {

/**
 * @brief The s-overlap operator: for hyperedges `f`, finds every hyperedge `e` that shares at least `s` vertices with
 *        `f`, without building the s-line graph.
 *
 * The overlap |e ∩ f| of every neighbour of `f` is counted in one pass over f's vertices and their hyperedges (an
 * E -> V -> E two-hop), in a hash table owned by the team that processes `f`. The work of `f` is
 * W(f) = sum over v in f of (deg(v) - 1) (with `pairs::upper`, only the hyperedges after f in each sorted list are
 * visited and counted), and each `f` goes to the team that fits it:
 * - W(f) <= `Config::tiny_max_work`: a sub-group, with a 256-slot table in local memory;
 * - W(f) <= `Config::small_max_work`: a sub-group, with a 1024-slot table in local memory;
 * - W(f) <= `Config::workgroup_max_work`: a work-group, with a 4096-slot table in local memory;
 * - W(f) <= `Config::global_table_slots` / 2: a work-group that partitions f's neighbour occurrences into hash buckets
 *   in a global buffer and counts each bucket in a local-memory table (detail::partitionCount), so no atomic touches
 *   global memory;
 * - W(f) < `Config::device_min_work`: the same with a second partition level, buffers sized per hyperedge and taken
 *   from two pools in batches, heaviest hyperedges first;
 * - larger: the whole device, one hyperedge at a time, with one dense counter array.
 * Hyperedges with fewer than `s` vertices are skipped before any counting. For s > 1, prefix filtering leaves the
 * min(s - 1, 2) highest-degree vertices of f out of the count and checks them only for the candidates found (see
 * detail::teamPlan); W(f) above is the work of the vertices left in.
 *
 * Once all of f's vertices are counted, `functor(f, e, overlap)` is called once for every `e != f` with
 * `overlap = |e ∩ f| >= s`. When it returns true and an output frontier is given, `e` is inserted into it.
 *
 * @code
 * // s-BFS: hyperedges at s-distance level + 1 from the frontier.
 * overlap::frontier(H, in, out, s, [=](auto f, auto e, auto overlap) {
 *   uint32_t expected = unreached;
 *   return sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(level[e])
 *       .compare_exchange_strong(expected, l + 1);
 * }).waitAndThrow();
 * @endcode
 */
namespace overlap {

/// @brief Which pairs a call reports.
enum class pairs {
  all,   ///< every s-neighbour e of every f (both (f, e) and (e, f) when both are processed)
  upper, ///< only e > f: each unordered pair once when every hyperedge is processed, at about half the work
};

/// @brief Tuning knobs of the operator. The defaults suit 256-wide work-groups and 48 KB of local memory.
struct Config {
  uint32_t tiny_max_work = 96;            ///< largest W(f) given to a sub-group with a 256-slot table (at most 128)
  uint32_t small_max_work = 480;          ///< largest W(f) given to a sub-group with a 1024-slot table (at most 512)
  uint32_t workgroup_max_work = 2048;     ///< largest W(f) given to a work-group with a 4096-slot table (at most 2048)
  uint32_t global_table_slots = 1u << 18; ///< slots of each work-group's global-memory table (a power of two)
  uint64_t device_min_work = 1ull << 24;  ///< smallest W(f) processed by the whole device rather than one work-group
  /// fraction of the device memory the two partition pools of the pooled tier may take (8 bytes per occurrence of a
  /// batch)
  float pool_memory_fraction = 0.4f;
  uint32_t group_classify_from = 1024; ///< hyperedges with more vertices are classified by a work-group, not one work-item
  /// prefix filtering is used on a hyperedge of the global tier when the work it removes is at least this percentage of
  /// the work left; 0 disables it
  uint32_t filter_ratio = 25;
  bool try_local = false; ///< global tier without partitioning: first try a local-memory table, falling back to the global one
  /// global tier: partition f's neighbour occurrences into hash buckets in global memory (no atomics there), then count
  /// each bucket in a local-memory table
  bool partition = true;
};

/**
 * @brief Reusable device memory of the operator: the three work lists and the global-memory tables.
 *
 * Every call needs one; the overloads without it make a temporary one. Keep one across the iterations of an algorithm
 * to avoid an allocation and a fill per call.
 */
class Workspace {
public:
  Workspace(sycl::queue& q, size_t num_hyperedges, Config config = {}) : _q(q), _config(config), _m(num_hyperedges) {
    if ((_config.global_table_slots & (_config.global_table_slots - 1)) != 0) {
      throw std::invalid_argument("overlap::Config::global_table_slots must be a power of two");
    }
    _lists = memory::detail::memoryAlloc<uint32_t, memory::space::device>((detail::num_tiers + 1) * std::max<size_t>(_m, 1), _q);
    _counters = memory::detail::memoryAlloc<uint32_t, memory::space::shared>(num_counters, _q);
    _small = memory::detail::memoryAlloc<uint32_t, memory::space::device>(smallWords(), _q);
    _q.fill(_counters, 0u, num_counters).wait();
  }
  Workspace(const Workspace&) = delete;
  Workspace& operator=(const Workspace&) = delete;
  ~Workspace() {
    memory::detail::releaseUSM(_lists, _q);
    memory::detail::releaseUSM(_counters, _q);
    memory::detail::releaseUSM(_small, _q);
    memory::detail::releaseUSM(_keys, _q);
    memory::detail::releaseUSM(_counts, _q);
    memory::detail::releaseUSM(_buf, _q);
    memory::detail::releaseUSM(_dense, _q);
    memory::detail::releaseUSM(_plan, _q);
    memory::detail::releaseUSM(_pool, _q);
    memory::detail::releaseUSM(_pool2, _q);
    memory::detail::releaseUSM(_aux, _q);
  }

  const Config& config() const { return _config; }
  sycl::queue& queue() const { return _q; }
  uint32_t* list(int tier) const { return _lists + tier * std::max<size_t>(_m, 1); }
  /// counters[0..5]: list sizes, [6]: overflow flag, [7]: touched counters of the device tier, [8]: hyperedges left
  /// to the second classification pass (list(num_tiers))
  static constexpr size_t num_counters = 9;
  uint32_t* counters() const { return _counters; }
  /// one bit per hyperedge: set when it has fewer than s vertices, so it is never an s-neighbour
  uint32_t* small() const { return _small; }
  size_t smallWords() const { return (std::max<size_t>(_m, 1) + 31) / 32; }
  /// threshold the bitmap was last built for (0: never)
  uint32_t& smallFor() { return _small_for; }

  /// @brief Global tables for `groups` work-groups, filled empty; grown on demand and kept empty by the kernels.
  void ensureTables(size_t groups) {
    if (groups <= _table_groups) { return; }
    memory::detail::releaseUSM(_keys, _q);
    memory::detail::releaseUSM(_counts, _q);
    const size_t slots = groups * _config.global_table_slots;
    _keys = memory::detail::memoryAlloc<uint32_t, memory::space::device>(slots, _q);
    _counts = memory::detail::memoryAlloc<uint32_t, memory::space::device>(slots, _q);
    memory::detail::releaseUSM(_buf, _q);
    _buf = memory::detail::memoryAlloc<uint32_t, memory::space::device>(slots / 2, _q);
    _q.fill(_keys, detail::empty_key, slots);
    _q.fill(_counts, 0u, slots);
    _q.wait();
    _table_groups = groups;
  }
  uint32_t* keys() const { return _keys; }
  uint32_t* counts() const { return _counts; }
  /// partition buffer of the global tier: global_table_slots / 2 entries per work-group
  uint32_t* buffer() const { return _buf; }

  /// @brief Dense counters (zeroed) and touched lists for `groups` work-groups: group g uses dense() + 2 g m.
  void ensureDense(size_t groups) {
    if (groups <= _dense_groups) { return; }
    memory::detail::releaseUSM(_dense, _q);
    const size_t words = groups * 2 * std::max<size_t>(_m, 1);
    _dense = memory::detail::memoryAlloc<uint32_t, memory::space::device>(words, _q);
    _q.fill(_dense, 0u, words).wait();
    _dense_groups = groups;
  }
  uint32_t* dense() const { return _dense; }

  /// @brief Entries each of the two partition pools may hold within `Config::pool_memory_fraction` of the device memory.
  size_t poolBudget() const {
    const double budget
        = static_cast<double>(_q.get_device().template get_info<sycl::info::device::global_mem_size>()) * _config.pool_memory_fraction;
    return static_cast<size_t>(budget / 8.0);
  }
  /// @brief Two partition pools of `entries` each, and `n` 64-bit slots for per-hyperedge work and offsets.
  void ensurePool(size_t entries, size_t n) {
    if (entries > _pool_entries) {
      memory::detail::releaseUSM(_pool, _q);
      memory::detail::releaseUSM(_pool2, _q);
      _pool = memory::detail::memoryAlloc<uint32_t, memory::space::device>(entries, _q);
      _pool2 = memory::detail::memoryAlloc<uint32_t, memory::space::device>(entries, _q);
      _pool_entries = entries;
    }
    if (n > _aux_entries) {
      memory::detail::releaseUSM(_aux, _q);
      _aux = memory::detail::memoryAlloc<uint64_t, memory::space::device>(n, _q);
      _aux_entries = n;
    }
  }
  uint32_t* pool() const { return _pool; }
  uint32_t* pool2() const { return _pool2; }
  uint64_t* aux() const { return _aux; }
  /// @brief Device memory for the prefix-filtering plans of the device tier, grown on demand.
  void* plan(size_t bytes) {
    if (bytes > _plan_bytes) {
      memory::detail::releaseUSM(_plan, _q);
      _plan = memory::detail::memoryAlloc<uint64_t, memory::space::device>((bytes + 7) / 8, _q);
      _plan_bytes = bytes;
    }
    return _plan;
  }

private:
  sycl::queue& _q;
  Config _config;
  size_t _m;
  uint32_t* _lists = nullptr;
  uint32_t* _counters = nullptr;
  uint32_t* _small = nullptr;
  uint32_t _small_for = 0;
  uint32_t* _keys = nullptr;
  uint32_t* _counts = nullptr;
  uint32_t* _buf = nullptr;
  size_t _table_groups = 0;
  uint32_t* _dense = nullptr;
  uint32_t* _pool = nullptr;
  uint32_t* _pool2 = nullptr;
  size_t _pool_entries = 0;
  uint64_t* _aux = nullptr;
  size_t _aux_entries = 0;
  size_t _dense_groups = 0;
  uint64_t* _plan = nullptr;
  size_t _plan_bytes = 0;
};

/**
 * @brief s-neighbours of every hyperedge in `in`; the hyperedges for which `functor` returns true go into `out`.
 *
 * @param H The hypergraph (HypergraphCSR, or any type satisfying graph::detail::HypergraphConcept; a graph is rejected
 *          at compile time).
 * @param in Hyperedge frontier (`sparse` or `mlb`), sized by `H.hyperedges()`.
 * @param out Output hyperedge frontier, of any type.
 * @param s The overlap threshold, at least 1.
 * @param functor `bool(f, e, overlap)`, called once per s-neighbour `e` of each `f` in `in`.
 * @param which `pairs::all` (default) or `pairs::upper` (only e > f).
 * @param ws Workspace to reuse across calls.
 * @return The event of the last kernel, already waited on.
 */
template<graph::detail::HypergraphConcept HypergraphT, typename T, frontier::frontier_type InT, frontier::frontier_type OutT, typename LambdaT>
sygraph::Event
frontier(HypergraphT& H, frontier::Frontier<T, InT>& in, frontier::Frontier<T, OutT>& out, uint32_t s, LambdaT functor, pairs which, Workspace& ws) {
  return detail::runFrontier(H, in, out.getDeviceFrontier(), std::max(s, 1u), functor, which == pairs::upper, ws);
}

template<graph::detail::HypergraphConcept HypergraphT, typename T, frontier::frontier_type InT, frontier::frontier_type OutT, typename LambdaT>
sygraph::Event
frontier(HypergraphT& H, frontier::Frontier<T, InT>& in, frontier::Frontier<T, OutT>& out, uint32_t s, LambdaT functor, pairs which = pairs::all) {
  Workspace ws(H.getQueue(), H.getHyperedgeCount());
  return frontier(H, in, out, s, functor, which == pairs::upper, ws);
}

/// @brief s-neighbours of every hyperedge in `in`, without an output frontier.
template<graph::detail::HypergraphConcept HypergraphT, typename T, frontier::frontier_type InT, typename LambdaT>
sygraph::Event frontier(HypergraphT& H, frontier::Frontier<T, InT>& in, uint32_t s, LambdaT functor, pairs which, Workspace& ws) {
  return detail::runFrontier(H, in, detail::NoOutput{}, std::max(s, 1u), functor, which == pairs::upper, ws);
}

/**
 * @brief s-neighbours of every hyperedge of the hypergraph: the edges of the s-line graph, reported to `functor`
 *        without being stored. With `pairs::upper` (default) each edge is reported once, as (f, e) with f < e.
 */
template<graph::detail::HypergraphConcept HypergraphT, typename LambdaT>
sygraph::Event hyperedges(HypergraphT& H, uint32_t s, LambdaT functor, pairs which, Workspace& ws) {
  return detail::run(
      H,
      H.getHyperedgeCount(),
      [](size_t i) { return static_cast<uint32_t>(i); },
      detail::NoOutput{},
      std::max(s, 1u),
      functor,
      which == pairs::upper,
      ws);
}

template<graph::detail::HypergraphConcept HypergraphT, typename LambdaT>
sygraph::Event hyperedges(HypergraphT& H, uint32_t s, LambdaT functor, pairs which = pairs::upper) {
  Workspace ws(H.getQueue(), H.getHyperedgeCount());
  return hyperedges(H, s, functor, which == pairs::upper, ws);
}

} // namespace overlap
} // namespace operators
} // namespace sygraph
