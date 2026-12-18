/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <sycl/sycl.hpp>

#include <sygraph/frontier/frontier.hpp>
#include <sygraph/sycl/event.hpp>
#include <sygraph/utils/device.hpp>
#include <sygraph/utils/memory.hpp>
#include <sygraph/utils/profiler.hpp>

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

namespace detail {

inline constexpr uint32_t empty_key = 0xFFFFFFFFu;
inline constexpr uint32_t sg_size = 32;
inline constexpr uint32_t wg_size = 256;
inline constexpr uint32_t tiny_slots = 256;
inline constexpr uint32_t small_slots = 1024;
inline constexpr uint32_t wg_slots = 4096;
inline constexpr uint32_t try_slots = 8192;    ///< slots of the optimistic local table of the global tier
inline constexpr uint32_t bucket_slots = 2048; ///< local table of the partitioned global tier
inline constexpr uint32_t bucket_target = 512; ///< average occurrences per bucket the partition aims at
inline constexpr uint32_t max_buckets = 256;   ///< at most one bucket per work-item of a 256-wide work-group
inline constexpr uint32_t dense_wg = 512;      ///< work-group size of the dense and device tiers
inline constexpr uint32_t num_tiers = 6;
SYCL_EXTERNAL inline int tierOf(uint64_t work, uint32_t lim0, uint32_t lim1, uint32_t lim2, uint64_t lim3, uint64_t lim4) {
  return work == 0 ? -1 : work <= lim0 ? 0 : work <= lim1 ? 1 : work <= lim2 ? 2 : work <= lim3 ? 3 : work < lim4 ? 4 : 5;
}
inline constexpr uint32_t max_drop = 2; ///< most vertices prefix filtering leaves out of a hyperedge

/// @brief Multiplicative hash of a hyperedge id.
SYCL_EXTERNAL inline uint32_t hashKey(uint32_t k) { return k * 2654435761u; }

SYCL_EXTERNAL inline uint32_t nextPow2(uint32_t x) {
  uint32_t p = 1;
  while (p < x) { p <<= 1; }
  return p;
}

/// @brief Adds one to the count of `key` in an open-addressing table of `cap` slots (a power of two).
/// @return false if the table is full.
template<sycl::memory_scope Scope, sycl::access::address_space Space>
SYCL_EXTERNAL inline bool tableAdd(uint32_t* keys, uint32_t* counts, uint32_t cap, uint32_t key, uint32_t max_probes = 0xFFFFFFFFu) {
  uint32_t i = hashKey(key) & (cap - 1);
  const uint32_t probes = sycl::min(cap, max_probes);
  for (uint32_t probe = 0; probe < probes; ++probe) {
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, Scope, Space> k(keys[i]);
    uint32_t cur = k.load();
    if (cur == empty_key) {
      uint32_t expected = empty_key;
      if (k.compare_exchange_strong(expected, key) || expected == key) {
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, Scope, Space>(counts[i]).fetch_add(1u);
        return true;
      }
      cur = expected;
    }
    if (cur == key) {
      sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, Scope, Space>(counts[i]).fetch_add(1u);
      return true;
    }
    i = (i + 1) & (cap - 1);
  }
  return false;
}

/// @brief The part of vertex v's sorted hyperedge list a walk from f visits: all of it, or with `upper` only the
///        hyperedges after f (found by binary search), which halves the work of the e > f pairs.
struct PinRange {
  uint32_t start; ///< offset of the first hyperedge visited
  uint32_t len;   ///< how many are visited
  uint32_t work;  ///< how many of them are not f
};

template<typename DevH>
SYCL_EXTERNAL inline PinRange pinRange(const DevH& vdev, uint32_t v, uint32_t f, bool upper) {
  const uint32_t begin = static_cast<uint32_t>(vdev.getFirstEdge(v));
  const uint32_t deg = static_cast<uint32_t>(vdev.getDegree(v));
  if (!upper) { return {begin, deg, deg - 1u}; }
  const auto* adj = vdev.getColumnIndices();
  uint32_t lo = begin, hi = begin + deg;
  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo) / 2;
    if (static_cast<uint32_t>(adj[mid]) <= f) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return {lo, begin + deg - lo, begin + deg - lo};
}

/// @brief Output frontier stand-in when the caller gives none.
struct NoOutput {
  SYCL_EXTERNAL inline bool insert(uint32_t) const { return false; }
};

/// @brief The arguments every team needs, captured by value in the kernels.
template<typename DevH, typename OutDev, typename LambdaT>
struct Args {
  DevH vertices;   ///< vertex side: vertex -> its hyperedges
  DevH hyperedges; ///< hyperedge side: hyperedge -> its vertices
  OutDev out;
  LambdaT functor;
  uint32_t s;
  bool upper;
  uint32_t filter_ratio;
  uint64_t filter_from;  ///< smallest W(f) prefix filtering is considered for
  uint32_t* overflow;    ///< set when a table fills up
  const uint32_t* small; ///< bitmap of the hyperedges with fewer than s vertices (s > 1 only)
};

/// @brief Vertices of f left out of the count by prefix filtering, and the work of the rest.
struct Plan {
  uint64_t work = 0;               ///< two-hop work of the vertices of f that are counted (see pinRange)
  uint32_t d = 0;                  ///< how many vertices are left out
  uint32_t dropped[max_drop] = {}; ///< their positions in f
};

/// @brief How many vertices of a hyperedge of `fsize` vertices prefix filtering leaves out for threshold `s`.
SYCL_EXTERNAL inline uint32_t numDropped(uint32_t s, uint32_t fsize) {
  const uint32_t d = s > 0 ? s - 1 : 0;
  return sycl::min(sycl::min(d, max_drop), fsize);
}

/// @brief Whether leaving vertices out pays: checking a candidate costs a binary search, counting a pin one table update.
SYCL_EXTERNAL inline bool worthFiltering(uint32_t ratio, uint64_t from, uint64_t total, uint64_t kept) {
  return ratio > 0 && total >= from && 100ull * (total - kept) >= static_cast<uint64_t>(ratio) * kept;
}

/**
 * @brief Prefix filtering: picks the `min(s - 1, max_drop)` vertices of f with the most work and computes the work
 *        W'(f) of the others, over the team.
 *
 * A hyperedge e that shares at least s vertices with f shares at least one with any s - 1 vertices removed from f, so
 * counting only the remaining vertices finds every candidate; the left-out vertices are checked per candidate when
 * reporting (a binary search in e's sorted vertices). Leaving out the highest-degree vertices removes the most work.
 */
template<typename Team, typename A>
SYCL_EXTERNAL inline Plan teamPlan(const Team& team, const A& a, uint32_t f) {
  const uint32_t lid = static_cast<uint32_t>(team.get_local_linear_id());
  const uint32_t tsize = static_cast<uint32_t>(team.get_local_linear_range());
  const auto b = a.hyperedges.getFirstEdge(f);
  const uint32_t fsize = static_cast<uint32_t>(a.hyperedges.getDegree(f));
  const auto* pins = a.hyperedges.getColumnIndices();
  Plan plan;
  uint64_t work = 0;
  for (uint32_t j = lid; j < fsize; j += tsize) { work += pinRange(a.vertices, pins[b + j], f, a.upper).work; }
  const uint64_t total = sycl::reduce_over_group(team, work, sycl::plus<uint64_t>());
  plan.work = total;
  plan.d = a.filter_ratio > 0 && total >= a.filter_from ? numDropped(a.s, fsize) : 0;
  for (uint32_t r = 0; r < plan.d; ++r) {
    uint64_t best = 0;
    for (uint32_t j = lid; j < fsize; j += tsize) {
      bool taken = false;
      for (uint32_t q = 0; q < r; ++q) { taken |= plan.dropped[q] == j; }
      if (taken) { continue; }
      const uint64_t w = pinRange(a.vertices, pins[b + j], f, a.upper).work;
      best = sycl::max(best, (w << 32) | static_cast<uint64_t>(~j));
    }
    best = sycl::reduce_over_group(team, best, sycl::maximum<uint64_t>());
    plan.dropped[r] = ~static_cast<uint32_t>(best);
    plan.work -= best >> 32;
  }
  if (!worthFiltering(a.filter_ratio, a.filter_from, total, plan.work)) {
    plan.d = 0;
    plan.work = total;
  }
  return plan;
}

/// @brief Whether vertex `v` is in hyperedge `e` (binary search in its sorted vertices).
template<typename A>
SYCL_EXTERNAL inline bool contains(const A& a, uint32_t e, uint32_t v) {
  const auto* pins = a.hyperedges.getColumnIndices();
  auto lo = a.hyperedges.getFirstEdge(e);
  auto hi = lo + a.hyperedges.getDegree(e);
  while (lo < hi) {
    const auto mid = lo + (hi - lo) / 2;
    if (static_cast<uint32_t>(pins[mid]) < v) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo < a.hyperedges.getFirstEdge(e) + a.hyperedges.getDegree(e) && static_cast<uint32_t>(pins[lo]) == v;
}

/**
 * @brief Walks the two-hop neighbours of one hyperedge `f` with one team (a sub-group or a work-group) and passes each
 *        e to `sink(e)`, once per vertex f and e share (the vertices prefix filtering left out are skipped).
 *
 * The team walks f's vertices in chunks of its size: each member loads one vertex's degree, a scan over the team gives
 * the chunk's work, and every member then takes neighbour slots in turn (a binary search in the scanned degrees finds
 * the vertex), so a vertex of high degree is shared by the whole team. The team takes chunks `chunk0`,
 * `chunk0 + step`, ..., so several teams can split one hyperedge.
 *
 * `prefix` and `starts` hold `team size` entries of local memory.
 */
template<typename Team, typename A, typename Sink>
SYCL_EXTERNAL inline void walk(const Team& team,
                               const A& a,
                               uint32_t f,
                               const Plan& plan,
                               uint32_t chunk0,
                               uint32_t step,
                               uint32_t* prefix,
                               uint32_t* starts,
                               const Sink& sink) {
  const uint32_t lid = static_cast<uint32_t>(team.get_local_linear_id());
  const uint32_t tsize = static_cast<uint32_t>(team.get_local_linear_range());
  const auto fbegin = a.hyperedges.getFirstEdge(f);
  const uint32_t fsize = static_cast<uint32_t>(a.hyperedges.getDegree(f));
  const auto* fpins = a.hyperedges.getColumnIndices();
  const auto* vadj = a.vertices.getColumnIndices();
  for (uint64_t base = static_cast<uint64_t>(chunk0) * tsize; base < fsize; base += static_cast<uint64_t>(step) * tsize) {
    uint32_t deg = 0;
    uint32_t start = 0;
    if (base + lid < fsize) {
      const uint32_t pos = static_cast<uint32_t>(base) + lid;
      bool left_out = false;
      for (uint32_t q = 0; q < plan.d; ++q) { left_out |= plan.dropped[q] == pos; }
      if (!left_out) {
        const PinRange r = pinRange(a.vertices, static_cast<uint32_t>(fpins[fbegin + pos]), f, a.upper);
        deg = r.len;
        start = r.start;
      }
    }
    const uint32_t incl = sycl::inclusive_scan_over_group(team, deg, sycl::plus<uint32_t>());
    const uint32_t total = sycl::group_broadcast(team, incl, tsize - 1);
    prefix[lid] = incl;
    starts[lid] = start;
    sycl::group_barrier(team);
    for (uint32_t w = lid; w < total; w += tsize) {
      // first member whose inclusive prefix exceeds w
      uint32_t lo = 0, hi = tsize - 1;
      while (lo < hi) {
        const uint32_t mid = (lo + hi) / 2;
        if (prefix[mid] > w) {
          hi = mid;
        } else {
          lo = mid + 1;
        }
      }
      const uint32_t before = lo == 0 ? 0 : prefix[lo - 1];
      const uint32_t e = vadj[starts[lo] + (w - before)];
      if (e == f || (a.upper && e < f)) { continue; }
      if (a.s > 1 && ((a.small[e / 32] >> (e % 32)) & 1u)) { continue; }
      sink(e);
    }
    sycl::group_barrier(team);
  }
}

/// @brief Adds the left-out vertices that `e` contains to its count `c`, and reports (f, e, c) when c >= s.
template<typename A>
SYCL_EXTERNAL inline void report(const A& a, uint32_t f, const Plan& plan, uint32_t e, uint32_t c) {
  if (c + plan.d < a.s) { return; }
  const auto fbegin = a.hyperedges.getFirstEdge(f);
  const auto* fpins = a.hyperedges.getColumnIndices();
  for (uint32_t q = 0; q < plan.d; ++q) { c += contains(a, e, static_cast<uint32_t>(fpins[fbegin + plan.dropped[q]])) ? 1u : 0u; }
  if (c >= a.s && a.functor(f, e, c)) { a.out.insert(e); }
}

/// @brief Counts the s-neighbours of `f` in a `cap`-slot hash table owned by the team, reports them and empties it.
template<sycl::memory_scope Scope, sycl::access::address_space Space, typename Team, typename A>
SYCL_EXTERNAL inline void processHyperedge(
    const Team& team, const A& a, uint32_t f, const Plan& plan, uint32_t cap, uint32_t* keys, uint32_t* counts, uint32_t* prefix, uint32_t* starts) {
  const uint32_t lid = static_cast<uint32_t>(team.get_local_linear_id());
  const uint32_t tsize = static_cast<uint32_t>(team.get_local_linear_range());
  walk(team, a, f, plan, 0, 1, prefix, starts, [&](uint32_t e) {
    if (!tableAdd<Scope, Space>(keys, counts, cap, e)) {
      sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(*a.overflow).store(1u);
    }
  });
  for (uint32_t slot = lid; slot < cap; slot += tsize) {
    const uint32_t e = keys[slot];
    if (e != empty_key) {
      report(a, f, plan, e, counts[slot]);
      keys[slot] = empty_key;
      counts[slot] = 0;
    }
  }
  sycl::group_barrier(team);
}

/// @brief Local packed table entry: hyperedge id in the high 24 bits, count in the low 8.
SYCL_EXTERNAL inline bool packedAdd(uint32_t* words, uint32_t cap, uint32_t e, uint32_t max_probes) {
  using ref = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>;
  uint32_t i = hashKey(e) & (cap - 1);
  for (uint32_t probe = 0; probe < max_probes; ++probe) {
    ref w(words[i]);
    uint32_t cur = w.load();
    if (cur == empty_key) {
      uint32_t expected = empty_key;
      if (w.compare_exchange_strong(expected, (e << 8) | 1u)) { return true; }
      cur = expected;
    }
    if ((cur >> 8) == e) { return (w.fetch_add(1u) & 0xFFu) < 0xF0u; } // near 255 the count would spill into the key
    i = (i + 1) & (cap - 1);
  }
  return false;
}

/**
 * @brief Optimistic attempt in a local-memory table smaller than the bound 2 W(f): it often suffices, because W(f)
 *        counts every shared vertex while the table holds distinct neighbours. Entries pack the id and an 8-bit count
 *        in one word, doubling the slots. On a long probe or a count near 255 the attempt is abandoned and the table
 *        emptied without reporting. Needs hyperedge ids below 2^24 - 1.
 * @return Whether f was counted and reported.
 */
template<typename Team, typename A>
SYCL_EXTERNAL inline bool tryLocal(
    const Team& team, const A& a, uint32_t f, const Plan& plan, uint32_t cap, uint32_t* words, uint32_t* failed, uint32_t* prefix, uint32_t* starts) {
  constexpr uint32_t max_probes = 32;
  using flag = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>;
  const uint32_t lid = static_cast<uint32_t>(team.get_local_linear_id());
  const uint32_t tsize = static_cast<uint32_t>(team.get_local_linear_range());
  if (lid == 0) { *failed = 0; }
  sycl::group_barrier(team);
  walk(team, a, f, plan, 0, 1, prefix, starts, [&](uint32_t e) {
    if (flag(*failed).load() == 0 && !packedAdd(words, cap, e, max_probes)) { flag(*failed).store(1u); }
  });
  const bool ok = *failed == 0;
  for (uint32_t slot = lid; slot < cap; slot += tsize) {
    const uint32_t w = words[slot];
    if (w != empty_key) {
      if (ok) { report(a, f, plan, w >> 8, w & 0xFFu); }
      words[slot] = empty_key;
    }
  }
  sycl::group_barrier(team);
  return ok;
}

/// @brief Local-memory scratch of the partitioned counting: two levels of bucket offsets and a small hash table.
struct PartitionScratch {
  uint32_t* hist;    ///< max_buckets
  uint32_t* cursor;  ///< max_buckets
  uint32_t* hist2;   ///< max_buckets
  uint32_t* cursor2; ///< max_buckets
  uint32_t* lkeys;   ///< bucket_slots
  uint32_t* lcounts; ///< bucket_slots
  uint32_t* prefix;  ///< team size
  uint32_t* starts;  ///< team size
};

/// @brief Counts the `n` occurrences `src[0..n)` (all of one bucket) in a hash table and reports f's s-neighbours among
///        them: in local memory when they fit, else in the work-group's global table.
template<typename Team, typename A>
SYCL_EXTERNAL inline void countBucket(const Team& team,
                                      const A& a,
                                      uint32_t f,
                                      const Plan& plan,
                                      const uint32_t* src,
                                      uint32_t n,
                                      const PartitionScratch& ls,
                                      uint32_t* gkeys,
                                      uint32_t* gcounts,
                                      uint32_t gcap) {
  const uint32_t lid = static_cast<uint32_t>(team.get_local_linear_id());
  const uint32_t tsize = static_cast<uint32_t>(team.get_local_linear_range());
  const bool local = 2 * n <= bucket_slots;
  const uint32_t cap = local ? nextPow2(2 * n) : sycl::min(gcap, nextPow2(2 * n));
  uint32_t* keys = local ? ls.lkeys : gkeys;
  uint32_t* counts = local ? ls.lcounts : gcounts;
  for (uint32_t j = lid; j < n; j += tsize) {
    const uint32_t e = src[j];
    const bool ok = local ? tableAdd<sycl::memory_scope::work_group, sycl::access::address_space::local_space>(keys, counts, cap, e)
                          : tableAdd<sycl::memory_scope::device, sycl::access::address_space::global_space>(keys, counts, cap, e);
    if (!ok) { sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(*a.overflow).store(1u); }
  }
  sycl::group_barrier(team);
  for (uint32_t slot = lid; slot < cap; slot += tsize) {
    const uint32_t e = keys[slot];
    if (e != empty_key) {
      report(a, f, plan, e, counts[slot]);
      keys[slot] = empty_key;
      counts[slot] = 0;
    }
  }
  sycl::group_barrier(team);
}

/// @brief Exclusive scan of `nb` <= team size bucket counts in `hist`, written to `hist` (starts) and `cursor`.
template<typename Team>
SYCL_EXTERNAL inline void scanBuckets(const Team& team, uint32_t nb, uint32_t* hist, uint32_t* cursor) {
  const uint32_t lid = static_cast<uint32_t>(team.get_local_linear_id());
  const uint32_t mine = lid < nb ? hist[lid] : 0u;
  const uint32_t ex = sycl::exclusive_scan_over_group(team, mine, sycl::plus<uint32_t>());
  sycl::group_barrier(team);
  if (lid < nb) {
    hist[lid] = ex;
    cursor[lid] = ex;
  }
  sycl::group_barrier(team);
}

/// @brief log2 of the bucket count that brings `n` occurrences to about `bucket_target` per bucket (at most max_buckets).
SYCL_EXTERNAL inline uint32_t bucketBits(uint64_t n) {
  uint32_t logp = 0;
  while ((1u << logp) < max_buckets && (static_cast<uint64_t>(bucket_target) << logp) < n) { ++logp; }
  return logp;
}

/**
 * @brief Partitioned counting of one hyperedge by a work-group, without atomics in global memory.
 *
 * Global-memory hash tables pay a random read-modify-write in DRAM per occurrence. Here the work-group walks f twice:
 * the first walk builds a histogram of hash buckets of the neighbour ids in local memory, the second scatters each
 * occurrence into its bucket of `buf` (positions from local counters). Each bucket is then counted in a local-memory
 * table and reported. When a bucket is still too large for the local table (W(f) above max_buckets x bucket_target, or
 * a skewed hash), it is partitioned again on the next hash bits into `buf2`, and a sub-bucket still too large is counted
 * in the work-group's global table.
 *
 * `buf` and `buf2` hold at least W(f) entries each.
 */
template<typename Team, typename A>
SYCL_EXTERNAL inline void partitionCount(const Team& team,
                                         const A& a,
                                         uint32_t f,
                                         const Plan& plan,
                                         uint32_t* buf,
                                         uint32_t* buf2,
                                         uint32_t* gkeys,
                                         uint32_t* gcounts,
                                         uint32_t gcap,
                                         const PartitionScratch& ls) {
  using lref = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>;
  const uint32_t lid = static_cast<uint32_t>(team.get_local_linear_id());
  const uint32_t tsize = static_cast<uint32_t>(team.get_local_linear_range());
  const uint32_t logp = bucketBits(plan.work);
  const uint32_t nb = 1u << logp;
  auto bucket = [=](uint32_t e) { return logp == 0 ? 0u : hashKey(e) >> (32 - logp); };
  for (uint32_t b = lid; b < nb; b += tsize) { ls.hist[b] = 0; }
  sycl::group_barrier(team);
  walk(team, a, f, plan, 0, 1, ls.prefix, ls.starts, [&](uint32_t e) { lref(ls.hist[bucket(e)]).fetch_add(1u); });
  scanBuckets(team, nb, ls.hist, ls.cursor);
  walk(team, a, f, plan, 0, 1, ls.prefix, ls.starts, [&](uint32_t e) { buf[lref(ls.cursor[bucket(e)]).fetch_add(1u)] = e; });
  for (uint32_t b = 0; b < nb; ++b) {
    const uint32_t b0 = ls.hist[b];
    const uint32_t n = ls.cursor[b] - b0;
    if (n == 0) { continue; }
    if (2 * n <= bucket_slots || buf2 == nullptr) {
      countBucket(team, a, f, plan, buf + b0, n, ls, gkeys, gcounts, gcap);
      continue;
    }
    // second level on the hash bits below the first level's
    const uint32_t logq = bucketBits(n);
    const uint32_t nq = 1u << logq;
    auto sub = [=](uint32_t e) { return (hashKey(e) << logp) >> (32 - logq); };
    for (uint32_t q = lid; q < nq; q += tsize) { ls.hist2[q] = 0; }
    sycl::group_barrier(team);
    for (uint32_t j = lid; j < n; j += tsize) { lref(ls.hist2[sub(buf[b0 + j])]).fetch_add(1u); }
    sycl::group_barrier(team);
    scanBuckets(team, nq, ls.hist2, ls.cursor2);
    for (uint32_t j = lid; j < n; j += tsize) {
      const uint32_t e = buf[b0 + j];
      buf2[b0 + lref(ls.cursor2[sub(e)]).fetch_add(1u)] = e;
    }
    sycl::group_barrier(team);
    for (uint32_t q = 0; q < nq; ++q) {
      const uint32_t q0 = ls.hist2[q];
      const uint32_t nqq = ls.cursor2[q] - q0;
      if (nqq > 0) { countBucket(team, a, f, plan, buf2 + b0 + q0, nqq, ls, gkeys, gcounts, gcap); }
    }
  }
}

/// @brief Dense counting: adds one to `counts[e]`, and appends e to `touched` the first time.
template<sycl::memory_scope CounterScope, sycl::access::address_space CounterSpace>
SYCL_EXTERNAL inline void denseAdd(uint32_t* counts, uint32_t* touched, uint32_t* ntouched, uint32_t e) {
  if (sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(counts[e]).fetch_add(1u) == 0) {
    touched[sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, CounterScope, CounterSpace>(*ntouched).fetch_add(1u)] = e;
  }
}

} // namespace detail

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

namespace detail {

/// @brief Sub-group tiers: each sub-group of a `WG`-wide work-group owns a `Slots`-slot table in local memory.
template<uint32_t Slots, uint32_t WG, typename A>
sycl::event launchSubgroupTier(sycl::queue& q, const A& args, const uint32_t* list, uint32_t n, size_t cu) {
  constexpr uint32_t sgs = WG / sg_size;
  const size_t groups = std::min<size_t>((n + sgs - 1) / sgs, cu * 32);
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> keys(Slots * sgs, h);
    sycl::local_accessor<uint32_t, 1> counts(Slots * sgs, h);
    sycl::local_accessor<uint32_t, 1> prefix(WG, h);
    sycl::local_accessor<uint32_t, 1> starts(WG, h);
    h.parallel_for(sycl::nd_range<1>{groups * WG, WG}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(sg_size)]] {
      auto sg = it.get_sub_group();
      const uint32_t sgid = sg.get_group_linear_id();
      uint32_t* k = &keys[sgid * Slots];
      uint32_t* c = &counts[sgid * Slots];
      for (uint32_t i = sg.get_local_linear_id(); i < Slots; i += sg_size) {
        k[i] = empty_key;
        c[i] = 0;
      }
      sycl::group_barrier(sg);
      const uint32_t nsg = static_cast<uint32_t>(it.get_group_range(0)) * sgs;
      for (uint32_t i = static_cast<uint32_t>(it.get_group_linear_id()) * sgs + sgid; i < n; i += nsg) {
        const uint32_t f = list[i];
        const Plan plan = teamPlan(sg, args, f);
        const uint32_t table = sycl::min(Slots, nextPow2(2u * static_cast<uint32_t>(plan.work)));
        processHyperedge<sycl::memory_scope::sub_group, sycl::access::address_space::local_space>(
            sg, args, f, plan, table, k, c, &prefix[sgid * sg_size], &starts[sgid * sg_size]);
      }
    });
  });
}

/**
 * @brief Runs the operator on the `count` hyperedges `get(i)`, i < count.
 *
 * A classification kernel sorts the hyperedges into four tiers by W(f) (one atomic per sub-group and tier), then one
 * kernel per non-empty tier runs over its list with a persistent grid.
 */
/// @brief Prefix filtering is considered only for the global tier, where a table update is costly enough to repay the
///        binary searches of the check; in the local-memory tiers it loses.
inline uint64_t filterFrom(const Config& cfg) { return std::min(cfg.workgroup_max_work, wg_slots / 2) + 1; }

template<typename HypergraphT, typename GetT, typename OutDev, typename LambdaT>
sygraph::Event run(HypergraphT& H, size_t count, GetT get, OutDev out, uint32_t s, LambdaT functor, pairs which, Workspace& ws) {
  auto& q = ws.queue();
  const Config cfg = ws.config();
  uint32_t* counters = ws.counters();
  q.fill(counters, 0u, Workspace::num_counters).wait();
  if (count == 0) { return {}; }

  using A = Args<std::remove_cvref_t<decltype(H.vertices().getDeviceGraph())>, OutDev, LambdaT>;
  A args{H.vertices().getDeviceGraph(),
         H.hyperedges().getDeviceGraph(),
         out,
         functor,
         s,
         which == pairs::upper,
         cfg.filter_ratio,
         filterFrom(cfg),
         counters + 6,
         ws.small()};

  const size_t cu = sygraph::detail::device::getNumComputeUnits(q);
  uint32_t* lists[num_tiers] = {ws.list(0), ws.list(1), ws.list(2), ws.list(3), ws.list(4), ws.list(5)};

  // 0. the bitmap of hyperedges too small to be s-neighbours, built once per workspace and s (H does not change)
  if (s > 1 && ws.smallFor() != s) {
    const auto hdev = args.hyperedges;
    uint32_t* small = ws.small();
    const size_t words = ws.smallWords();
    const size_t m = H.getHyperedgeCount();
    q.parallel_for(sycl::range<1>{words}, [=](sycl::id<1> w) {
       uint32_t bits = 0;
       for (uint32_t b = 0; b < 32; ++b) {
         const size_t e = w * 32 + b;
         if (e < m && static_cast<uint32_t>(hdev.getDegree(static_cast<uint32_t>(e))) < s) { bits |= 1u << b; }
       }
       small[w] = bits;
     }).wait_and_throw();
    ws.smallFor() = s;
  }

  // 1. classification: one work-item per hyperedge, appends aggregated per sub-group; hyperedges of more than
  //    `deferred_from` vertices are left to a second pass with one work-group each
  const uint32_t lim0 = std::min(cfg.tiny_max_work, tiny_slots / 2), lim1 = std::min(cfg.small_max_work, small_slots / 2),
                 lim2 = std::min(cfg.workgroup_max_work, wg_slots / 2);
  const uint64_t lim3 = cfg.global_table_slots / 2;
  const uint64_t lim4 = std::max<uint64_t>(cfg.device_min_work, lim3 + 1);
  uint32_t* deferred = ws.list(num_tiers);
  const uint32_t deferred_from = cfg.group_classify_from;
  {
    const auto hdev = args.hyperedges;
    const auto vdev = args.vertices;
    const uint32_t ratio = cfg.filter_ratio;
    const bool upper = args.upper;
    const uint32_t from = args.filter_from;
    uint32_t* l0 = lists[0];
    uint32_t* l1 = lists[1];
    uint32_t* l2 = lists[2];
    uint32_t* l3 = lists[3];
    uint32_t* l4 = lists[4];
    uint32_t* l5 = lists[5];
    uint32_t* l6 = deferred;
    const size_t global = ((count + wg_size - 1) / wg_size) * wg_size;
    auto e = q.parallel_for(sycl::nd_range<1>{global, wg_size}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(sg_size)]] {
      auto sg = it.get_sub_group();
      const size_t i = it.get_global_linear_id();
      int tier = -1;
      uint32_t f = 0;
      uint64_t work = 0;
      if (i < count) {
        f = static_cast<uint32_t>(get(i));
        const uint32_t fsize = static_cast<uint32_t>(hdev.getDegree(f));
        if (fsize > deferred_from) {
          tier = num_tiers;
        } else if (fsize >= s) {
          const auto* pins = hdev.getColumnIndices();
          const auto b = hdev.getFirstEdge(f);
          // W'(f): the work left after prefix filtering drops the d highest degrees (see teamPlan)
          const uint32_t d = ratio > 0 ? numDropped(s, fsize) : 0;
          uint32_t top[max_drop] = {};
          for (uint32_t k = 0; k < fsize; ++k) {
            uint32_t deg = pinRange(vdev, static_cast<uint32_t>(pins[b + k]), f, upper).work;
            work += deg;
            for (uint32_t q = 0; q < d; ++q) {
              if (deg > top[q]) {
                const uint32_t t = top[q];
                top[q] = deg;
                deg = t;
              }
            }
          }
          uint64_t kept = work;
          for (uint32_t q = 0; q < d; ++q) { kept -= top[q]; }
          if (d > 0 && worthFiltering(ratio, from, work, kept)) { work = kept; }
          tier = tierOf(work, lim0, lim1, lim2, lim3, lim4);
        }
      }
      for (int t = 0; t <= static_cast<int>(num_tiers); ++t) {
        const uint32_t mine = tier == t ? 1u : 0u;
        const uint32_t off = sycl::exclusive_scan_over_group(sg, mine, sycl::plus<uint32_t>());
        const uint32_t tot = sycl::reduce_over_group(sg, mine, sycl::plus<uint32_t>());
        if (tot == 0) { continue; }
        uint32_t base = 0;
        if (sg.leader()) {
          base = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(counters[t == num_tiers ? 8 : t]).fetch_add(tot);
        }
        base = sycl::group_broadcast(sg, base, 0);
        uint32_t* list = t == 0 ? l0 : t == 1 ? l1 : t == 2 ? l2 : t == 3 ? l3 : t == 4 ? l4 : t == 5 ? l5 : l6;
        if (mine) { list[base + off] = f; }
      }
    });
    e.wait_and_throw();
    sygraph::Profiler::addEvent(e, "overlap_classify");
  }
  if (const uint32_t nd = counters[8]; nd > 0) {
    const size_t groups = std::min<size_t>(nd, cu * 8);
    auto e = q.parallel_for(sycl::nd_range<1>{groups * wg_size, wg_size}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(sg_size)]] {
      auto g = it.get_group();
      for (uint32_t i = static_cast<uint32_t>(it.get_group_linear_id()); i < nd; i += static_cast<uint32_t>(it.get_group_range(0))) {
        const uint32_t f = deferred[i];
        const Plan plan = teamPlan(g, args, f);
        const int tier = args.hyperedges.getDegree(f) >= s ? tierOf(plan.work, lim0, lim1, lim2, lim3, lim4) : -1;
        if (it.get_local_linear_id() == 0 && tier >= 0) {
          const uint32_t slot = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(counters[tier]).fetch_add(1u);
          lists[tier][slot] = f;
        }
      }
    });
    e.wait_and_throw();
    sygraph::Profiler::addEvent(e, "overlap_classify_large");
  }
  const uint32_t n0 = counters[0], n1 = counters[1], n2 = counters[2], n3 = counters[3], n4 = counters[4], n5 = counters[5];

  // The tiers touch disjoint hyperedges, so they could run concurrently; they are serialised here for simplicity.
  sycl::event last;
  // 2. tiny tier: one sub-group, 256 slots
  if (n0 > 0) {
    last = launchSubgroupTier<tiny_slots, wg_size>(q, args, lists[0], n0, cu);
    last.wait_and_throw();
    sygraph::Profiler::addEvent(last, "overlap_tiny");
  }
  // 3. small tier: one sub-group, 1024 slots, four sub-groups per work-group
  if (n1 > 0) {
    last = launchSubgroupTier<small_slots, 128>(q, args, lists[1], n1, cu);
    last.wait_and_throw();
    sygraph::Profiler::addEvent(last, "overlap_small");
  }
  // 4. work-group tier: a 4096-slot table in local memory, sized down to 2 W(f) per hyperedge
  if (n2 > 0) {
    const size_t groups = std::min<size_t>(n2, cu * 8);
    const uint32_t* l2 = lists[2];
    last = q.submit([&](sycl::handler& h) {
      sycl::local_accessor<uint32_t, 1> keys(wg_slots, h);
      sycl::local_accessor<uint32_t, 1> counts(wg_slots, h);
      sycl::local_accessor<uint32_t, 1> prefix(wg_size, h);
      sycl::local_accessor<uint32_t, 1> starts(wg_size, h);
      h.parallel_for(sycl::nd_range<1>{groups * wg_size, wg_size}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(sg_size)]] {
        auto g = it.get_group();
        for (uint32_t i = it.get_local_linear_id(); i < wg_slots; i += wg_size) {
          keys[i] = empty_key;
          counts[i] = 0;
        }
        sycl::group_barrier(g);
        for (uint32_t i = static_cast<uint32_t>(it.get_group_linear_id()); i < n2; i += static_cast<uint32_t>(it.get_group_range(0))) {
          const uint32_t f = l2[i];
          const Plan plan = teamPlan(g, args, f);
          const uint32_t table = sycl::min(wg_slots, nextPow2(2u * static_cast<uint32_t>(plan.work)));
          processHyperedge<sycl::memory_scope::work_group, sycl::access::address_space::local_space>(
              g, args, f, plan, table, &keys[0], &counts[0], &prefix[0], &starts[0]);
        }
      });
    });
    last.wait_and_throw();
    sygraph::Profiler::addEvent(last, "overlap_workgroup");
  }
  // 5. global tier: a hash table of at least 2 W(f) slots in global memory per work-group
  if (n3 > 0) {
    const size_t groups = std::min<size_t>(n3, cu * 8);
    ws.ensureTables(groups);
    const uint32_t cap = cfg.global_table_slots;
    uint32_t* gkeys = ws.keys();
    uint32_t* gcounts = ws.counts();
    const uint32_t* l3 = lists[3];
    const bool try_local = cfg.try_local && H.getHyperedgeCount() < (1u << 24) - 1;
    const bool partition = cfg.partition;
    uint32_t* gbuf = ws.buffer();
    const uint32_t lw = try_local && !partition ? try_slots : 1; // local memory only for the mode in use
    const uint32_t bw = partition ? bucket_slots : 1;
    last = q.submit([&](sycl::handler& h) {
      sycl::local_accessor<uint32_t, 1> prefix(wg_size, h);
      sycl::local_accessor<uint32_t, 1> starts(wg_size, h);
      sycl::local_accessor<uint32_t, 1> lwords(lw, h);
      sycl::local_accessor<uint32_t, 1> failed(1, h);
      sycl::local_accessor<uint32_t, 1> hist(max_buckets, h);
      sycl::local_accessor<uint32_t, 1> cursor(max_buckets, h);
      sycl::local_accessor<uint32_t, 1> bkeys(bw, h);
      sycl::local_accessor<uint32_t, 1> bcounts(bw, h);
      h.parallel_for(sycl::nd_range<1>{groups * wg_size, wg_size}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(sg_size)]] {
        auto g = it.get_group();
        uint32_t* k = gkeys + it.get_group_linear_id() * cap;
        uint32_t* c = gcounts + it.get_group_linear_id() * cap;
        uint32_t* buf = gbuf + it.get_group_linear_id() * (cap / 2);
        for (uint32_t i = it.get_local_linear_id(); i < lw; i += wg_size) { lwords[i] = empty_key; }
        for (uint32_t i = it.get_local_linear_id(); i < bw; i += wg_size) {
          bkeys[i] = empty_key;
          bcounts[i] = 0;
        }
        sycl::group_barrier(g);
        for (uint32_t i = static_cast<uint32_t>(it.get_group_linear_id()); i < n3; i += static_cast<uint32_t>(it.get_group_range(0))) {
          const uint32_t f = l3[i];
          const Plan plan = teamPlan(g, args, f);
          if (partition) {
            const PartitionScratch ls{&hist[0], &cursor[0], nullptr, nullptr, &bkeys[0], &bcounts[0], &prefix[0], &starts[0]};
            partitionCount(g, args, f, plan, buf, nullptr, k, c, cap, ls);
            continue;
          }
          if (try_local && tryLocal(g, args, f, plan, try_slots, &lwords[0], &failed[0], &prefix[0], &starts[0])) { continue; }
          const uint32_t table = sycl::min(cap, nextPow2(2u * static_cast<uint32_t>(plan.work)));
          processHyperedge<sycl::memory_scope::device, sycl::access::address_space::global_space>(
              g, args, f, plan, table, k, c, &prefix[0], &starts[0]);
        }
      });
    });
    last.wait_and_throw();
    sygraph::Profiler::addEvent(last, "overlap_global");
  }
  // 6. pooled tier: partitioned counting with buffers sized to each hyperedge, taken from two pools in batches
  const size_t m = H.getHyperedgeCount();
  if (n4 > 0) {
    const size_t groups = std::min<size_t>(n4, cu * 8);
    ws.ensureTables(groups);
    ws.ensurePool(0, n4);
    uint64_t* aux = ws.aux();
    const uint32_t* l4 = lists[4];
    // the work of each hyperedge gives its buffer size
    q.parallel_for(sycl::nd_range<1>{groups * wg_size, wg_size}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(sg_size)]] {
       for (uint32_t i = static_cast<uint32_t>(it.get_group_linear_id()); i < n4; i += static_cast<uint32_t>(it.get_group_range(0))) {
         const Plan plan = teamPlan(it.get_group(), args, l4[i]);
         if (it.get_local_linear_id() == 0) { aux[i] = plan.work; }
       }
     }).wait_and_throw();
    std::vector<uint64_t> offsets(n4);
    std::vector<uint32_t> ids(n4);
    q.copy(aux, offsets.data(), n4).wait();
    q.copy(lists[4], ids.data(), n4).wait();
    {
      // heaviest first, so a batch does not end waiting on one large hyperedge started last
      std::vector<uint32_t> order(n4);
      for (uint32_t i = 0; i < n4; ++i) { order[i] = i; }
      std::sort(order.begin(), order.end(), [&](uint32_t x, uint32_t y) { return offsets[x] > offsets[y]; });
      std::vector<uint64_t> w(n4);
      std::vector<uint32_t> f(n4);
      for (uint32_t i = 0; i < n4; ++i) {
        w[i] = offsets[order[i]];
        f[i] = ids[order[i]];
      }
      offsets.swap(w);
      q.copy(f.data(), lists[4], n4).wait();
    }
    uint64_t total = 0;
    for (auto w : offsets) { total += w; }
    const uint64_t budget = std::max<uint64_t>(ws.poolBudget(), lim4);
    ws.ensurePool(static_cast<size_t>(std::min<uint64_t>(total, budget)), n4);
    // batches whose buffers fit the pools; offsets are relative to the batch
    std::vector<std::pair<uint32_t, uint32_t>> batches;
    uint64_t used = 0;
    uint32_t first = 0;
    for (uint32_t i = 0; i < n4; ++i) {
      const uint64_t w = offsets[i];
      if (used + w > budget) {
        batches.emplace_back(first, i);
        first = i;
        used = 0;
      }
      offsets[i] = used;
      used += w;
    }
    batches.emplace_back(first, n4);
    aux = ws.aux();
    q.copy(offsets.data(), aux, n4).wait();
    const uint32_t cap = cfg.global_table_slots;
    uint32_t* gkeys = ws.keys();
    uint32_t* gcounts = ws.counts();
    uint32_t* pool = ws.pool();
    uint32_t* pool2 = ws.pool2();
    for (const auto& [i0, i1] : batches) {
      const size_t bgroups = std::min<size_t>(i1 - i0, groups);
      last = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> prefix(wg_size, h);
        sycl::local_accessor<uint32_t, 1> starts(wg_size, h);
        sycl::local_accessor<uint32_t, 1> hist(max_buckets, h);
        sycl::local_accessor<uint32_t, 1> cursor(max_buckets, h);
        sycl::local_accessor<uint32_t, 1> hist2(max_buckets, h);
        sycl::local_accessor<uint32_t, 1> cursor2(max_buckets, h);
        sycl::local_accessor<uint32_t, 1> bkeys(bucket_slots, h);
        sycl::local_accessor<uint32_t, 1> bcounts(bucket_slots, h);
        const uint32_t b0 = i0, b1 = i1;
        h.parallel_for(sycl::nd_range<1>{bgroups * wg_size, wg_size}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(sg_size)]] {
          auto g = it.get_group();
          for (uint32_t i = it.get_local_linear_id(); i < bucket_slots; i += wg_size) {
            bkeys[i] = empty_key;
            bcounts[i] = 0;
          }
          sycl::group_barrier(g);
          uint32_t* k = gkeys + it.get_group_linear_id() * cap;
          uint32_t* c = gcounts + it.get_group_linear_id() * cap;
          const PartitionScratch ls{&hist[0], &cursor[0], &hist2[0], &cursor2[0], &bkeys[0], &bcounts[0], &prefix[0], &starts[0]};
          for (uint32_t i = b0 + static_cast<uint32_t>(it.get_group_linear_id()); i < b1; i += static_cast<uint32_t>(it.get_group_range(0))) {
            const uint32_t f = l4[i];
            const Plan plan = teamPlan(g, args, f);
            partitionCount(g, args, f, plan, pool + aux[i], pool2 + aux[i], k, c, cap, ls);
          }
        });
      });
      last.wait_and_throw();
      sygraph::Profiler::addEvent(last, "overlap_pooled");
    }
  }
  if (n5 > 0) { ws.ensureDense(1); }
  // 7. device tier: each hyperedge in turn by every work-group, splitting its vertices, into the first dense array
  if (n5 > 0) {
    std::vector<uint32_t> huge(n5);
    q.copy(lists[5], huge.data(), n5).wait();
    const size_t groups = cu * 4;
    uint32_t* cnt = ws.dense();
    uint32_t* touched = cnt + m;
    uint32_t* nt = counters + 7;
    // the plans of all of them at once, one work-group per hyperedge (one group per plan in turn idled the device)
    Plan* plans = static_cast<Plan*>(ws.plan(sizeof(Plan) * n5));
    const uint32_t* l5 = lists[5];
    last = q.submit([&](sycl::handler& h) {
      h.depends_on(last);
      h.parallel_for(sycl::nd_range<1>{std::min<size_t>(n5, groups) * dense_wg, dense_wg},
                     [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(sg_size)]] {
                       for (uint32_t i = static_cast<uint32_t>(it.get_group_linear_id()); i < n5; i += static_cast<uint32_t>(it.get_group_range(0))) {
                         const Plan plan = teamPlan(it.get_group(), args, l5[i]);
                         if (it.get_local_linear_id() == 0) { plans[i] = plan; }
                       }
                     });
    });
    for (uint32_t i = 0; i < n5; ++i) {
      const uint32_t f = huge[i];
      const Plan* planbuf = plans + i;
      auto e0 = q.submit([&](sycl::handler& h) {
        h.depends_on(last);
        h.single_task([=]() { *nt = 0; });
      });
      auto e1 = q.submit([&](sycl::handler& h) {
        h.depends_on(e0);
        sycl::local_accessor<uint32_t, 1> prefix(dense_wg, h);
        sycl::local_accessor<uint32_t, 1> starts(dense_wg, h);
        h.parallel_for(sycl::nd_range<1>{groups * dense_wg, dense_wg}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(sg_size)]] {
          const Plan plan = *planbuf;
          walk(it.get_group(),
               args,
               f,
               plan,
               static_cast<uint32_t>(it.get_group_linear_id()),
               static_cast<uint32_t>(it.get_group_range(0)),
               &prefix[0],
               &starts[0],
               [&](uint32_t e) { denseAdd<sycl::memory_scope::device, sycl::access::address_space::global_space>(cnt, touched, nt, e); });
        });
      });
      last = q.submit([&](sycl::handler& h) {
        h.depends_on(e1);
        h.parallel_for(sycl::nd_range<1>{groups * dense_wg, dense_wg}, [=](sycl::nd_item<1> it) {
          const Plan plan = *planbuf;
          const uint32_t n = *nt;
          for (uint32_t j = static_cast<uint32_t>(it.get_global_linear_id()); j < n; j += static_cast<uint32_t>(it.get_global_range(0))) {
            const uint32_t e = touched[j];
            report(args, f, plan, e, cnt[e]);
            cnt[e] = 0;
          }
        });
      });
    }
    last.wait_and_throw();
    sygraph::Profiler::addEvent(last, "overlap_device");
  }
  if (counters[6] != 0) { throw std::runtime_error("overlap: a hash table overflowed; raise overlap::Config::global_table_slots"); }
  return {last};
}

/// @brief Lists the elements of an MLB frontier into `list`; returns how many.
template<typename T>
uint32_t listMlb(const frontier::Frontier<T, frontier::frontier_type::mlb>& in, uint32_t* list, uint32_t* counter, sycl::queue& q) {
  in.computeActiveFrontier().wait_and_throw();
  auto dev = in.getDeviceFrontier();
  uint32_t words = 0;
  q.copy(dev.getOffsetsSize(), &words, 1).wait();
  q.fill(counter, 0u, 1).wait();
  if (words == 0) { return 0; }
  const uint32_t range = dev.getBitmapRange();
  const size_t n = dev.getNumElems();
  q.parallel_for(sycl::range<1>{words}, [=](sycl::id<1> w) {
     const int word = dev.getOffsets()[w];
     const auto bits = dev.getData()[word];
     for (uint32_t b = 0; b < range; ++b) {
       const size_t idx = static_cast<size_t>(word) * range + b;
       if (idx < n && (bits & (static_cast<decltype(bits)>(1) << b))) {
         const uint32_t slot = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(*counter).fetch_add(1u);
         list[slot] = static_cast<uint32_t>(idx);
       }
     }
   }).wait_and_throw();
  uint32_t count = 0;
  q.copy(counter, &count, 1).wait();
  return count;
}

template<typename HypergraphT, typename T, frontier::frontier_type InT, typename OutDev, typename LambdaT>
sygraph::Event runFrontier(HypergraphT& H, frontier::Frontier<T, InT>& in, OutDev out, uint32_t s, LambdaT functor, pairs which, Workspace& ws) {
  static_assert(sizeof(T) == sizeof(uint32_t), "overlap supports 32-bit hyperedge ids");
  auto& q = ws.queue();
  if constexpr (InT == frontier::frontier_type::sparse) {
    const size_t count = in.size();
    auto list = in.getDeviceFrontier().getVertexList();
    return run(H, count, [=](size_t i) { return list[static_cast<uint32_t>(i)]; }, out, s, functor, which, ws);
  } else if constexpr (InT == frontier::frontier_type::mlb) {
    // the tier lists are rewritten by run(), so list the frontier into scratch memory first
    const size_t m = H.getHyperedgeCount();
    uint32_t* list = memory::detail::memoryAlloc<uint32_t, memory::space::device>(std::max<size_t>(m, 1), q);
    uint32_t* counter = memory::detail::memoryAlloc<uint32_t, memory::space::device>(1, q);
    const uint32_t count = listMlb(in, list, counter, q);
    auto e = run(H, count, [=](size_t i) { return list[i]; }, out, s, functor, which, ws);
    memory::detail::releaseUSM(list, q);
    memory::detail::releaseUSM(counter, q);
    return e;
  } else {
    static_assert(InT == frontier::frontier_type::sparse || InT == frontier::frontier_type::mlb, "overlap reads sparse or mlb frontiers");
  }
}

} // namespace detail

/**
 * @brief s-neighbours of every hyperedge in `in`; the hyperedges for which `functor` returns true go into `out`.
 *
 * @param H The hypergraph (HypergraphCSR).
 * @param in Hyperedge frontier (`sparse` or `mlb`), sized by `H.hyperedges()`.
 * @param out Output hyperedge frontier, of any type.
 * @param s The overlap threshold, at least 1.
 * @param functor `bool(f, e, overlap)`, called once per s-neighbour `e` of each `f` in `in`.
 * @param which `pairs::all` (default) or `pairs::upper` (only e > f).
 * @param ws Workspace to reuse across calls.
 * @return The event of the last kernel, already waited on.
 */
template<typename HypergraphT, typename T, frontier::frontier_type InT, frontier::frontier_type OutT, typename LambdaT>
sygraph::Event
frontier(HypergraphT& H, frontier::Frontier<T, InT>& in, frontier::Frontier<T, OutT>& out, uint32_t s, LambdaT functor, pairs which, Workspace& ws) {
  return detail::runFrontier(H, in, out.getDeviceFrontier(), std::max(s, 1u), functor, which, ws);
}

template<typename HypergraphT, typename T, frontier::frontier_type InT, frontier::frontier_type OutT, typename LambdaT>
sygraph::Event
frontier(HypergraphT& H, frontier::Frontier<T, InT>& in, frontier::Frontier<T, OutT>& out, uint32_t s, LambdaT functor, pairs which = pairs::all) {
  Workspace ws(H.getQueue(), H.getHyperedgeCount());
  return frontier(H, in, out, s, functor, which, ws);
}

/// @brief s-neighbours of every hyperedge in `in`, without an output frontier.
template<typename HypergraphT, typename T, frontier::frontier_type InT, typename LambdaT>
sygraph::Event frontier(HypergraphT& H, frontier::Frontier<T, InT>& in, uint32_t s, LambdaT functor, pairs which, Workspace& ws) {
  return detail::runFrontier(H, in, detail::NoOutput{}, std::max(s, 1u), functor, which, ws);
}

/**
 * @brief s-neighbours of every hyperedge of the hypergraph: the edges of the s-line graph, reported to `functor`
 *        without being stored. With `pairs::upper` (default) each edge is reported once, as (f, e) with f < e.
 */
template<typename HypergraphT, typename LambdaT>
sygraph::Event hyperedges(HypergraphT& H, uint32_t s, LambdaT functor, pairs which, Workspace& ws) {
  return detail::run(
      H, H.getHyperedgeCount(), [](size_t i) { return static_cast<uint32_t>(i); }, detail::NoOutput{}, std::max(s, 1u), functor, which, ws);
}

template<typename HypergraphT, typename LambdaT>
sygraph::Event hyperedges(HypergraphT& H, uint32_t s, LambdaT functor, pairs which = pairs::upper) {
  Workspace ws(H.getQueue(), H.getHyperedgeCount());
  return hyperedges(H, s, functor, which, ws);
}

} // namespace overlap
} // namespace operators
} // namespace sygraph
