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
#include <sygraph/operators/overlap/common.hpp>
#include <sygraph/sycl/event.hpp>
#include <sygraph/utils/device.hpp>
#include <sygraph/utils/memory.hpp>
#include <sygraph/utils/profiler.hpp>

namespace sygraph {
namespace operators {
namespace overlap {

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

/// @brief Prefix filtering is considered only for the global tier, where a table update is costly enough to repay the
///        binary searches of the check; in the local-memory tiers it loses.
template<typename ConfigT>
inline uint64_t filterFrom(const ConfigT& cfg) {
  return std::min<uint64_t>(cfg.workgroup_max_work, wg_slots / 2) + 1;
}

/**
 * @brief Runs the operator (`upper`: only pairs with e > f) on the `count` hyperedges `get(i)`, i < count.
 *
 * A classification kernel sorts the hyperedges into four tiers by W(f) (one atomic per sub-group and tier), then one
 * kernel per non-empty tier runs over its list with a persistent grid.
 */

template<typename HypergraphT, typename GetT, typename OutDev, typename LambdaT, typename WorkspaceT>
sygraph::Event run(HypergraphT& H, size_t count, GetT get, OutDev out, uint32_t s, LambdaT functor, bool upper, WorkspaceT& ws) {
  static_assert(sizeof(typename std::remove_cvref_t<decltype(H.hyperedges())>::vertex_t) == sizeof(uint32_t),
                "overlap supports 32-bit vertex and hyperedge ids");
  auto& q = ws.queue();
  const auto cfg = ws.config();
  uint32_t* counters = ws.counters();
  q.fill(counters, 0u, WorkspaceT::num_counters).wait();
  if (count == 0) { return {}; }

  using A = Args<std::remove_cvref_t<decltype(H.vertices().getDeviceGraph())>, OutDev, LambdaT>;
  A args{H.vertices().getDeviceGraph(),
         H.hyperedges().getDeviceGraph(),
         out,
         functor,
         s,
         upper,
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

template<typename HypergraphT, typename T, frontier::frontier_type InT, typename OutDev, typename LambdaT, typename WorkspaceT>
sygraph::Event runFrontier(HypergraphT& H, frontier::Frontier<T, InT>& in, OutDev out, uint32_t s, LambdaT functor, bool upper, WorkspaceT& ws) {
  static_assert(sizeof(T) == sizeof(uint32_t), "overlap supports 32-bit hyperedge ids");
  auto& q = ws.queue();
  if constexpr (InT == frontier::frontier_type::sparse) {
    const size_t count = in.size();
    auto list = in.getDeviceFrontier().getVertexList();
    return run(H, count, [=](size_t i) { return list[static_cast<uint32_t>(i)]; }, out, s, functor, upper, ws);
  } else if constexpr (InT == frontier::frontier_type::mlb) {
    // the tier lists are rewritten by run(), so list the frontier into scratch memory first
    const size_t m = H.getHyperedgeCount();
    uint32_t* list = memory::detail::memoryAlloc<uint32_t, memory::space::device>(std::max<size_t>(m, 1), q);
    uint32_t* counter = memory::detail::memoryAlloc<uint32_t, memory::space::device>(1, q);
    const uint32_t count = listMlb(in, list, counter, q);
    auto e = run(H, count, [=](size_t i) { return list[i]; }, out, s, functor, upper, ws);
    memory::detail::releaseUSM(list, q);
    memory::detail::releaseUSM(counter, q);
    return e;
  } else {
    static_assert(InT == frontier::frontier_type::sparse || InT == frontier::frontier_type::mlb, "overlap reads sparse or mlb frontiers");
  }
}

} // namespace detail

} // namespace overlap
} // namespace operators
} // namespace sygraph
