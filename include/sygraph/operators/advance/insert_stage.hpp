/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include <sygraph/utils/counters.hpp>

namespace sygraph {
namespace operators {
namespace advance {
namespace detail {

/// @brief Output frontiers whose inserts can be staged: sparse device views (word-level insert and a vertex list).
template<typename OutFrontierDevT>
concept StageableFrontier = requires(const OutFrontierDevT& f) {
  f.insertWord(0U, typename OutFrontierDevT::bitmap_type{0});
  f.getVertexList().reserve(0U);
};

/// @brief Placeholder for kernels whose output frontier cannot be staged.
struct NoInsertStage {};

/**
 * @brief Work-group staging of the inserts of an advance into a sparse output frontier.
 *
 * Without staging, each new vertex costs one atomic fetch-or on its bitmap word and one atomic add on the vertex list
 * counter, which every work-item of the device shares. The stage instead collects the inserts of a work-group in local
 * memory, in a small hash table keyed by bitmap word:
 *
 * ```
 * keys[h]  = index of a level-0 word of the output frontier   (empty_key if the slot is free)
 * masks[h] = OR of the bits inserted into that word so far
 * ```
 *
 * flush() then writes the table back with group collectives:
 * - one fetch-or per distinct word, whose old value tells exactly which bits are new for the whole device;
 * - one atomic add on the list counter per chunk of `group size` entries, after a group scan of the new bits, so the
 *   work-group writes its new vertices as one contiguous block of the list.
 *
 * Rules:
 * - insert() may be called by any work-item at any time. When it finds no free slot after a few probes, it inserts
 *   directly into the global frontier, so a full table never loses an insert.
 * - reset(), shouldFlush() and flush() contain group barriers: every work-item of the group must call them at the same
 *   point (uniform control flow), e.g. after a group barrier that ends a tile.
 * - Until the next flush(), staged vertices are not visible in the output frontier.
 *
 * @tparam OutFrontierDevT The output frontier's device view (SparseDevice).
 */
template<typename OutFrontierDevT>
class InsertStage {
public:
  using bitmap_type = typename OutFrontierDevT::bitmap_type;
  static constexpr uint32_t empty_key = ~0U;
  static constexpr uint32_t max_probes = 8;

  /// Number of hash-table slots. A power of two.
  static constexpr uint32_t capacity = 2048;
  /// Local memory used per work-group, in bytes.
  static constexpr size_t local_bytes = capacity * (sizeof(uint32_t) + sizeof(bitmap_type)) + sizeof(uint32_t);

  InsertStage(sycl::local_accessor<uint32_t, 1> keys, sycl::local_accessor<bitmap_type, 1> masks, sycl::local_accessor<uint32_t, 1> used)
      : _keys(keys), _masks(masks), _used(used) {}

  /// @brief Empties the table. Called by every work-item of the group.
  SYCL_EXTERNAL inline void reset(const sycl::nd_item<1>& item) const {
    const auto group = item.get_group();
    for (uint32_t h = static_cast<uint32_t>(item.get_local_linear_id()); h < capacity; h += static_cast<uint32_t>(group.get_local_linear_range())) {
      _keys[h] = empty_key;
      _masks[h] = 0;
    }
    if (group.leader()) { _used[0] = 0; }
    sycl::group_barrier(group);
  }

  /// @brief Stages `vertex` for insertion into `out`. Any work-item, any time.
  SYCL_EXTERNAL inline void insert(const OutFrontierDevT& out, uint32_t vertex, const sycl::nd_item<1>& item, const CounterDevice& counters) const {
    const uint32_t range = out.getBitmapRange();
    const uint32_t word = vertex / range;
    const bitmap_type bit = static_cast<bitmap_type>(static_cast<bitmap_type>(1) << (vertex % range));

    uint32_t h = hash(word);
    for (uint32_t probe = 0; probe < max_probes; probe++) {
      sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space> key(_keys[h]);
      uint32_t expected = empty_key;
      counters.add(item, counter::local_atomics);
      if (key.compare_exchange_strong(expected, word)) {
        // This work-item claimed the slot for `word`.
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space> used(_used[0]);
        used.fetch_add(1U);
        counters.add(item, counter::local_atomics);
        expected = word;
      }
      if (expected == word) {
        sycl::atomic_ref<bitmap_type, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space> mask(_masks[h]);
        mask.fetch_or(bit);
        counters.add(item, counter::local_atomics);
        return;
      }
      h = (h + 1) & (capacity - 1);
    }
    // No free slot nearby: insert directly (lists the vertex if it is new).
    const bool present = sygraph::counters_enabled && out.check(vertex);
    const bool inserted = out.insert(vertex);
    if (!present) { counters.add(item, counter::global_atomics, inserted ? 2U : 1U); }
  }

  /// @brief Whether the table is at least half full. Call after a group barrier, from every work-item of the group.
  SYCL_EXTERNAL inline bool shouldFlush() const { return _used[0] >= capacity / 2; }

  /**
   * @brief Writes the staged inserts to `out` and empties the table. Called by every work-item of the group.
   *
   * Does nothing (but synchronise the group) when the table is empty.
   */
  SYCL_EXTERNAL inline void flush(const sycl::nd_item<1>& item, const OutFrontierDevT& out, const CounterDevice& counters) const {
    const auto group = item.get_group();
    const uint32_t lid = static_cast<uint32_t>(item.get_local_linear_id());
    const uint32_t group_size = static_cast<uint32_t>(group.get_local_linear_range());
    const uint32_t range = out.getBitmapRange();
    const auto& list = out.getVertexList();

    sycl::group_barrier(group); // every insert() of the group is done
    if (_used[0] == 0) { return; }
    if (group.leader()) { counters.add(item, counter::flushes); }

    // Same trip count for every work-item, so the collectives below are reached uniformly.
    for (uint32_t chunk = 0; chunk < capacity; chunk += group_size) {
      const uint32_t h = chunk + lid;
      uint32_t word = empty_key;
      bitmap_type new_bits = 0;
      if (h < capacity && _keys[h] != empty_key) {
        word = _keys[h];
        new_bits = out.insertWord(word, _masks[h]); // one global atomic per distinct word
        counters.add(item, counter::global_atomics);
        _keys[h] = empty_key;
        _masks[h] = 0;
      }

      // One list reservation for the whole chunk; each work-item writes its new vertices at its scan offset.
      const uint32_t count = static_cast<uint32_t>(sycl::popcount(new_bits));
      uint32_t offset = sycl::exclusive_scan_over_group(group, count, sycl::plus<uint32_t>());
      const uint32_t total = sycl::group_broadcast(group, offset + count, group_size - 1);
      uint32_t base = 0;
      if (group.leader() && total > 0) {
        base = list.reserve(total);
        counters.add(item, counter::global_atomics);
      }
      base = sycl::group_broadcast(group, base, 0);

      while (new_bits != 0) {
        const uint32_t bit = static_cast<uint32_t>(sycl::ctz(new_bits));
        list.write(base + offset++, word * range + bit);
        new_bits &= static_cast<bitmap_type>(new_bits - 1);
      }
    }

    if (group.leader()) { _used[0] = 0; }
    sycl::group_barrier(group);
  }

private:
  sycl::local_accessor<uint32_t, 1> _keys;
  sycl::local_accessor<bitmap_type, 1> _masks;
  sycl::local_accessor<uint32_t, 1> _used;

  static inline uint32_t hash(uint32_t word) {
    word ^= word >> 16;
    word *= 0x45d9f3bU;
    word ^= word >> 16;
    return word & (capacity - 1);
  }
};

} // namespace detail
} // namespace advance
} // namespace operators
} // namespace sygraph
