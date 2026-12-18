/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <cstdint>

#include <sycl/sycl.hpp>

namespace sygraph {
namespace operators {
namespace overlap {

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

} // namespace overlap
} // namespace operators
} // namespace sygraph
