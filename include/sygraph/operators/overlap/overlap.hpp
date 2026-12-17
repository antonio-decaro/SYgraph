/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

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
 * W(f) = sum over v in f of (deg(v) - 1), and each `f` goes to the team that fits it:
 * - W(f) <= `Config::tiny_max_work`: a sub-group, with a 256-slot table in local memory;
 * - W(f) <= `Config::small_max_work`: a sub-group, with a 1024-slot table in local memory;
 * - W(f) <= `Config::workgroup_max_work`: a work-group, with a 4096-slot table in local memory;
 * - larger: a work-group, with a table in global memory, split into passes over a partition of the neighbour ids when
 *   it does not fit.
 * Hyperedges with fewer than `s` vertices are skipped before any counting. For s > 1, prefix filtering leaves the
 * min(s - 1, 8) highest-degree vertices of f out of the count and checks them only for the candidates found (see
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
  /// prefix filtering is used on a hyperedge of the global tier when the work it removes is at least this percentage of
  /// the work left; 0 disables it
  uint32_t filter_ratio = 25;
};

namespace detail {

inline constexpr uint32_t empty_key = 0xFFFFFFFFu;
inline constexpr uint32_t sg_size = 32;
inline constexpr uint32_t wg_size = 256;
inline constexpr uint32_t tiny_slots = 256;
inline constexpr uint32_t small_slots = 1024;
inline constexpr uint32_t wg_slots = 4096;
inline constexpr uint32_t num_tiers = 4;
inline constexpr uint32_t max_drop = 2; ///< most vertices prefix filtering leaves out of a hyperedge

/// @brief Multiplicative hash of a hyperedge id.
SYCL_EXTERNAL inline uint32_t hashKey(uint32_t k) { return k * 2654435761u; }
/// @brief A second, independent hash, used to split the neighbours into passes.
SYCL_EXTERNAL inline uint32_t passKey(uint32_t k) { return (k ^ (k >> 16)) * 0x45d9f3bu; }

SYCL_EXTERNAL inline uint32_t nextPow2(uint32_t x) {
  uint32_t p = 1;
  while (p < x) { p <<= 1; }
  return p;
}

/// @brief Adds one to the count of `key` in an open-addressing table of `cap` slots (a power of two).
/// @return false if the table is full.
template<sycl::memory_scope Scope, sycl::access::address_space Space>
SYCL_EXTERNAL inline bool tableAdd(uint32_t* keys, uint32_t* counts, uint32_t cap, uint32_t key) {
  uint32_t i = hashKey(key) & (cap - 1);
  for (uint32_t probe = 0; probe < cap; ++probe) {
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
  uint32_t filter_from;  ///< smallest W(f) prefix filtering is considered for
  uint32_t* overflow;    ///< set when a table fills up
  const uint32_t* small; ///< bitmap of the hyperedges with fewer than s vertices (s > 1 only)
};

/// @brief Vertices of f left out of the count by prefix filtering, and the work of the rest.
struct Plan {
  uint32_t work = 0;               ///< sum of deg(v) - 1 over the vertices of f that are counted
  uint32_t d = 0;                  ///< how many vertices are left out
  uint32_t dropped[max_drop] = {}; ///< their positions in f
};

/// @brief How many vertices of a hyperedge of `fsize` vertices prefix filtering leaves out for threshold `s`.
SYCL_EXTERNAL inline uint32_t numDropped(uint32_t s, uint32_t fsize) {
  const uint32_t d = s > 0 ? s - 1 : 0;
  return sycl::min(sycl::min(d, max_drop), fsize);
}

/// @brief Whether leaving vertices out pays: checking a candidate costs a binary search, counting a pin one table update.
SYCL_EXTERNAL inline bool worthFiltering(uint32_t ratio, uint32_t from, uint32_t total, uint32_t kept) {
  return ratio > 0 && total >= from && 100ull * static_cast<uint64_t>(total - kept) >= static_cast<uint64_t>(ratio) * kept;
}

/**
 * @brief Prefix filtering: picks the `min(s - 1, max_drop)` vertices of f with the highest degree and computes the work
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
  uint32_t work = 0;
  for (uint32_t j = lid; j < fsize; j += tsize) { work += static_cast<uint32_t>(a.vertices.getDegree(pins[b + j])) - 1u; }
  const uint32_t total = sycl::reduce_over_group(team, work, sycl::plus<uint32_t>());
  plan.work = total;
  plan.d = a.filter_ratio > 0 && total >= a.filter_from ? numDropped(a.s, fsize) : 0;
  for (uint32_t r = 0; r < plan.d; ++r) {
    uint64_t best = 0;
    for (uint32_t j = lid; j < fsize; j += tsize) {
      bool taken = false;
      for (uint32_t q = 0; q < r; ++q) { taken |= plan.dropped[q] == j; }
      if (taken) { continue; }
      const uint64_t deg = static_cast<uint64_t>(a.vertices.getDegree(pins[b + j]));
      best = sycl::max(best, (deg << 32) | static_cast<uint64_t>(~j));
    }
    best = sycl::reduce_over_group(team, best, sycl::maximum<uint64_t>());
    plan.dropped[r] = ~static_cast<uint32_t>(best);
    plan.work -= static_cast<uint32_t>(best >> 32) - 1u;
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
 * @brief Counts and reports the s-neighbours of one hyperedge `f` with one team (a sub-group or a work-group).
 *
 * The team walks f's vertices in chunks of its size: each member loads one vertex's degree, a scan over the team gives
 * the chunk's work, and every member then takes neighbour slots in turn (a binary search in the scanned degrees finds
 * the vertex), so a vertex of high degree is shared by the whole team.
 *
 * `prefix` and `starts` hold `team size` entries of local memory; `keys` and `counts` hold the table.
 */
template<sycl::memory_scope Scope, sycl::access::address_space Space, typename Team, typename A>
SYCL_EXTERNAL inline void processHyperedge(const Team& team,
                                           const A& a,
                                           uint32_t f,
                                           const Plan& plan,
                                           uint32_t cap,
                                           uint32_t passes,
                                           uint32_t* keys,
                                           uint32_t* counts,
                                           uint32_t* prefix,
                                           uint32_t* starts) {
  const uint32_t lid = static_cast<uint32_t>(team.get_local_linear_id());
  const uint32_t tsize = static_cast<uint32_t>(team.get_local_linear_range());
  const auto fbegin = a.hyperedges.getFirstEdge(f);
  const uint32_t fsize = static_cast<uint32_t>(a.hyperedges.getDegree(f));
  const auto* fpins = a.hyperedges.getColumnIndices();
  const auto* vadj = a.vertices.getColumnIndices();

  for (uint32_t pass = 0; pass < passes; ++pass) {
    // count
    for (uint32_t base = 0; base < fsize; base += tsize) {
      uint32_t deg = 0;
      uint32_t start = 0;
      if (base + lid < fsize) {
        const uint32_t pos = base + lid;
        bool left_out = false;
        for (uint32_t q = 0; q < plan.d; ++q) { left_out |= plan.dropped[q] == pos; }
        if (!left_out) {
          const uint32_t v = fpins[fbegin + pos];
          deg = static_cast<uint32_t>(a.vertices.getDegree(v));
          start = static_cast<uint32_t>(a.vertices.getFirstEdge(v));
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
        if (passes > 1 && passKey(e) % passes != pass) { continue; }
        if (!tableAdd<Scope, Space>(keys, counts, cap, e)) {
          sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(*a.overflow).store(1u);
        }
      }
      sycl::group_barrier(team);
    }
    // report, then empty the table for the next pass or hyperedge
    for (uint32_t slot = lid; slot < cap; slot += tsize) {
      const uint32_t e = keys[slot];
      if (e != empty_key) {
        uint32_t c = counts[slot];
        if (c + plan.d >= a.s) {
          for (uint32_t q = 0; q < plan.d; ++q) { c += contains(a, e, static_cast<uint32_t>(fpins[fbegin + plan.dropped[q]])) ? 1u : 0u; }
          if (c >= a.s && a.functor(f, e, c)) { a.out.insert(e); }
        }
        keys[slot] = empty_key;
        counts[slot] = 0;
      }
    }
    sycl::group_barrier(team);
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
    _lists = memory::detail::memoryAlloc<uint32_t, memory::space::device>(detail::num_tiers * std::max<size_t>(_m, 1), _q);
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
  }

  const Config& config() const { return _config; }
  sycl::queue& queue() const { return _q; }
  uint32_t* list(int tier) const { return _lists + tier * std::max<size_t>(_m, 1); }
  /// counters[0..3]: list sizes, [4]: largest W(f) in the global tier, [5]: overflow flag
  static constexpr size_t num_counters = 6;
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
    _q.fill(_keys, detail::empty_key, slots);
    _q.fill(_counts, 0u, slots);
    _q.wait();
    _table_groups = groups;
  }
  uint32_t* keys() const { return _keys; }
  uint32_t* counts() const { return _counts; }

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
  size_t _table_groups = 0;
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
        const uint32_t table = sycl::min(Slots, nextPow2(2u * plan.work));
        processHyperedge<sycl::memory_scope::sub_group, sycl::access::address_space::local_space>(
            sg, args, f, plan, table, 1, k, c, &prefix[sgid * sg_size], &starts[sgid * sg_size]);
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
inline uint32_t filterFrom(const Config& cfg) { return std::min(cfg.workgroup_max_work, wg_slots / 2) + 1; }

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
         counters + 5,
         ws.small()};

  const size_t cu = sygraph::detail::device::getNumComputeUnits(q);
  uint32_t* lists[num_tiers] = {ws.list(0), ws.list(1), ws.list(2), ws.list(3)};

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

  // 1. classification: one work-item per hyperedge, appends aggregated per sub-group
  {
    const auto hdev = args.hyperedges;
    const auto vdev = args.vertices;
    const uint32_t limits[num_tiers - 1] = {
        std::min(cfg.tiny_max_work, tiny_slots / 2), std::min(cfg.small_max_work, small_slots / 2), std::min(cfg.workgroup_max_work, wg_slots / 2)};
    const uint32_t lim0 = limits[0], lim1 = limits[1], lim2 = limits[2];
    const uint32_t ratio = cfg.filter_ratio;
    const uint32_t from = args.filter_from;
    uint32_t* l0 = lists[0];
    uint32_t* l1 = lists[1];
    uint32_t* l2 = lists[2];
    uint32_t* l3 = lists[3];
    const size_t global = ((count + wg_size - 1) / wg_size) * wg_size;
    auto e = q.parallel_for(sycl::nd_range<1>{global, wg_size}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(sg_size)]] {
      auto sg = it.get_sub_group();
      const size_t i = it.get_global_linear_id();
      int tier = -1;
      uint32_t f = 0, work = 0;
      if (i < count) {
        f = static_cast<uint32_t>(get(i));
        const uint32_t fsize = static_cast<uint32_t>(hdev.getDegree(f));
        if (fsize >= s) {
          const auto* pins = hdev.getColumnIndices();
          const auto b = hdev.getFirstEdge(f);
          // W'(f): the work left after prefix filtering drops the d highest degrees (see teamPlan)
          const uint32_t d = ratio > 0 ? numDropped(s, fsize) : 0;
          uint32_t top[max_drop] = {};
          for (uint32_t k = 0; k < fsize; ++k) {
            uint32_t deg = static_cast<uint32_t>(vdev.getDegree(pins[b + k]));
            work += deg - 1u;
            for (uint32_t q = 0; q < d; ++q) {
              if (deg > top[q]) {
                const uint32_t t = top[q];
                top[q] = deg;
                deg = t;
              }
            }
          }
          uint32_t kept = work;
          for (uint32_t q = 0; q < d; ++q) { kept -= top[q] - 1u; }
          if (d > 0 && worthFiltering(ratio, from, work, kept)) { work = kept; }
          if (work > 0) { tier = work <= lim0 ? 0 : work <= lim1 ? 1 : work <= lim2 ? 2 : 3; }
        }
      }
      for (int t = 0; t < static_cast<int>(num_tiers); ++t) {
        const uint32_t mine = tier == t ? 1u : 0u;
        const uint32_t off = sycl::exclusive_scan_over_group(sg, mine, sycl::plus<uint32_t>());
        const uint32_t tot = sycl::reduce_over_group(sg, mine, sycl::plus<uint32_t>());
        if (tot == 0) { continue; }
        uint32_t base = 0;
        if (sg.leader()) { base = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(counters[t]).fetch_add(tot); }
        base = sycl::group_broadcast(sg, base, 0);
        uint32_t* list = t == 0 ? l0 : t == 1 ? l1 : t == 2 ? l2 : l3;
        if (mine) { list[base + off] = f; }
      }
      const uint32_t wmax = sycl::reduce_over_group(sg, tier == 3 ? work : 0u, sycl::maximum<uint32_t>());
      if (sg.leader() && wmax > 0) {
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(counters[4]).fetch_max(wmax);
      }
    });
    e.wait_and_throw();
    sygraph::Profiler::addEvent(e, "overlap_classify");
  }
  const uint32_t n0 = counters[0], n1 = counters[1], n2 = counters[2], n3 = counters[3];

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
          const uint32_t table = sycl::min(wg_slots, nextPow2(2u * plan.work));
          processHyperedge<sycl::memory_scope::work_group, sycl::access::address_space::local_space>(
              g, args, f, plan, table, 1, &keys[0], &counts[0], &prefix[0], &starts[0]);
        }
      });
    });
    last.wait_and_throw();
    sygraph::Profiler::addEvent(last, "overlap_workgroup");
  }
  // 5. global tier: a table of `global_table_slots` in global memory per work-group, in passes when 2 W(f) exceeds it
  if (n3 > 0) {
    const size_t groups = std::min<size_t>(n3, cu * 4);
    ws.ensureTables(groups);
    const uint32_t cap = cfg.global_table_slots;
    uint32_t* gkeys = ws.keys();
    uint32_t* gcounts = ws.counts();
    const uint32_t* l3 = lists[3];
    last = q.submit([&](sycl::handler& h) {
      sycl::local_accessor<uint32_t, 1> prefix(wg_size, h);
      sycl::local_accessor<uint32_t, 1> starts(wg_size, h);
      h.parallel_for(sycl::nd_range<1>{groups * wg_size, wg_size}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(sg_size)]] {
        auto g = it.get_group();
        uint32_t* k = gkeys + it.get_group_linear_id() * cap;
        uint32_t* c = gcounts + it.get_group_linear_id() * cap;
        for (uint32_t i = static_cast<uint32_t>(it.get_group_linear_id()); i < n3; i += static_cast<uint32_t>(it.get_group_range(0))) {
          const uint32_t f = l3[i];
          const Plan plan = teamPlan(g, args, f);
          const uint32_t work = plan.work;
          const uint32_t table = sycl::min(cap, nextPow2(2u * work));
          const uint32_t passes = (2u * work + table - 1) / table;
          processHyperedge<sycl::memory_scope::device, sycl::access::address_space::global_space>(
              g, args, f, plan, table, passes, k, c, &prefix[0], &starts[0]);
        }
      });
    });
    last.wait_and_throw();
    sygraph::Profiler::addEvent(last, "overlap_global");
  }
  if (counters[5] != 0) { throw std::runtime_error("overlap: a hash table overflowed; raise overlap::Config::global_table_slots"); }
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
