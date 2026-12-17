/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <sycl/sycl.hpp>

#include <sygraph/frontier/frontier.hpp>
#include <sygraph/operators/overlap/overlap.hpp>
#include <sygraph/utils/memory.hpp>

namespace sygraph {
namespace algorithms {

/**
 * @brief s-walk breadth-first search over the hyperedges of a hypergraph, without building its s-line graph.
 *
 * Two hyperedges are s-adjacent when they share at least `s` vertices. Level 0 is the source hyperedge; level k + 1
 * holds the hyperedges s-adjacent to one at level k and not reached before. Each level is one call of the s-overlap
 * operator over a sparse hyperedge frontier.
 *
 * @code
 * sygraph::algorithms::HypergraphSBFS sbfs{H, 2};
 * sbfs.init(source_hyperedge);
 * sbfs.run();
 * auto levels = sbfs.getLevels();
 * @endcode
 */
template<typename HypergraphT>
class HypergraphSBFS {
public:
  using level_t = uint32_t;

  HypergraphSBFS(HypergraphT& H, uint32_t s, operators::overlap::Config config = {})
      : _h(H), _s(s), _ws(H.getQueue(), H.getHyperedgeCount(), config) {}
  ~HypergraphSBFS() { memory::detail::releaseUSM(_level, _h.getQueue()); }
  HypergraphSBFS(const HypergraphSBFS&) = delete;
  HypergraphSBFS& operator=(const HypergraphSBFS&) = delete;

  static constexpr level_t unreached() { return UINT32_MAX; }

  void init(uint32_t source) {
    if (source >= _h.getHyperedgeCount()) { throw std::out_of_range("HypergraphSBFS source out of range"); }
    auto& q = _h.getQueue();
    memory::detail::releaseUSM(_level, q);
    _level = memory::detail::memoryAlloc<level_t, memory::space::device>(_h.getHyperedgeCount(), q);
    q.fill(_level, unreached(), _h.getHyperedgeCount()).wait();
    q.fill(_level + source, level_t{0}, 1).wait();
    _source = source;
  }

  /// @brief Runs the search; returns the number of levels.
  size_t run() {
    if (_level == nullptr) { throw std::runtime_error("HypergraphSBFS instance not initialized"); }
    auto& q = _h.getQueue();
    using fv = frontier::frontier_view;
    using ft = frontier::frontier_type;
    auto in = frontier::makeFrontier<fv::vertex, ft::sparse>(q, _h.hyperedges());
    auto out = frontier::makeFrontier<fv::vertex, ft::sparse>(q, _h.hyperedges());
    in.insert(_source);
    level_t* level = _level;
    size_t levels = 0;
    for (level_t l = 0; !in.empty(); ++l) {
      operators::overlap::frontier(
          _h,
          in,
          out,
          _s,
          [=](uint32_t, uint32_t e, uint32_t) {
            level_t expected = unreached();
            return sycl::atomic_ref<level_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(level[e]).compare_exchange_strong(expected,
                                                                                                                                        l + 1);
          },
          operators::overlap::pairs::all,
          _ws)
          .waitAndThrow();
      frontier::swap(in, out);
      out.clear();
      ++levels;
    }
    return levels;
  }

  std::vector<level_t> getLevels() const {
    std::vector<level_t> levels(_h.getHyperedgeCount());
    _h.getQueue().copy(_level, levels.data(), levels.size()).wait();
    return levels;
  }

private:
  HypergraphT& _h;
  uint32_t _s;
  operators::overlap::Workspace _ws;
  level_t* _level = nullptr;
  uint32_t _source = 0;
};

/**
 * @brief s-connected components of the hyperedges, in one pass of the s-overlap operator over every hyperedge.
 *
 * Every s-line edge (f, e) found by the operator is merged at once into a lock-free union-find (hooking the larger
 * root under the smaller), so the s-line graph is never stored. Afterwards each hyperedge's label is the smallest
 * hyperedge id of its component. Hyperedges with fewer than s vertices are their own components.
 */
template<typename HypergraphT>
class HypergraphSCC {
public:
  HypergraphSCC(HypergraphT& H, uint32_t s, operators::overlap::Config config = {}) : _h(H), _s(s), _config(config) {}
  ~HypergraphSCC() { memory::detail::releaseUSM(_parent, _h.getQueue()); }
  HypergraphSCC(const HypergraphSCC&) = delete;
  HypergraphSCC& operator=(const HypergraphSCC&) = delete;

  void run() {
    auto& q = _h.getQueue();
    const size_t m = _h.getHyperedgeCount();
    memory::detail::releaseUSM(_parent, q);
    _parent = memory::detail::memoryAlloc<uint32_t, memory::space::device>(std::max<size_t>(m, 1), q);
    uint32_t* parent = _parent;
    q.parallel_for(sycl::range<1>{m}, [=](sycl::id<1> i) { parent[i] = static_cast<uint32_t>(i); }).wait();
    operators::overlap::Workspace ws(q, m, _config);
    operators::overlap::hyperedges(
        _h,
        _s,
        [=](uint32_t f, uint32_t e, uint32_t) {
          auto find = [=](uint32_t x) {
            while (true) {
              const uint32_t p = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(parent[x]).load();
              if (p == x) { return x; }
              x = p;
            }
          };
          uint32_t a = f, b = e;
          while (true) {
            a = find(a);
            b = find(b);
            if (a == b) { break; }
            if (a > b) { std::swap(a, b); }
            uint32_t expected = b;
            if (sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(parent[b]).compare_exchange_strong(expected, a)) {
              break;
            }
          }
          return false;
        },
        operators::overlap::pairs::upper,
        ws)
        .waitAndThrow();
    // flatten: every hyperedge points to its root, the smallest id of its component
    q.parallel_for(sycl::range<1>{m}, [=](sycl::id<1> i) {
       uint32_t r = static_cast<uint32_t>(i);
       while (parent[r] != r) { r = parent[r]; }
       parent[i] = r;
     }).wait();
  }

  std::vector<uint32_t> getLabels() const {
    std::vector<uint32_t> labels(_h.getHyperedgeCount());
    _h.getQueue().copy(_parent, labels.data(), labels.size()).wait();
    return labels;
  }

private:
  HypergraphT& _h;
  uint32_t _s;
  operators::overlap::Config _config;
  uint32_t* _parent = nullptr;
};

/**
 * @brief Number of s-line edges (pairs f < e with |f ∩ e| >= s), counted without storing them.
 *
 * The count is spread over 1024 counters, picked by the pair, so the reports do not all hit one atomic.
 */
template<typename HypergraphT>
uint64_t countSLineEdges(HypergraphT& H, uint32_t s, operators::overlap::Workspace& ws) {
  constexpr uint32_t slots = 1024;
  auto& q = H.getQueue();
  unsigned long long* counts = memory::detail::memoryAlloc<unsigned long long, memory::space::device>(slots, q);
  q.fill(counts, 0ull, slots).wait();
  operators::overlap::hyperedges(
      H,
      s,
      [=](uint32_t f, uint32_t e, uint32_t) {
        sycl::atomic_ref<unsigned long long, sycl::memory_order::relaxed, sycl::memory_scope::device>(counts[(f * 31u + e) % slots]).fetch_add(1ull);
        return false;
      },
      operators::overlap::pairs::upper,
      ws)
      .waitAndThrow();
  std::vector<unsigned long long> host(slots);
  q.copy(counts, host.data(), slots).wait();
  memory::detail::releaseUSM(counts, q);
  uint64_t total = 0;
  for (auto c : host) { total += c; }
  return total;
}

/**
 * @brief The s-line graph as an edge list (f, e, overlap) with f < e, built with two passes of the s-overlap
 *        operator: one to count the edges, one to write them.
 */
template<typename HypergraphT>
std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> sLineGraph(HypergraphT& H, uint32_t s, operators::overlap::Config config = {}) {
  auto& q = H.getQueue();
  operators::overlap::Workspace ws(q, H.getHyperedgeCount(), config);
  const size_t edges = countSLineEdges(H, s, ws);
  unsigned long long* count = memory::detail::memoryAlloc<unsigned long long, memory::space::shared>(1, q);
  *count = 0;
  if (3 * edges * sizeof(uint32_t) > q.get_device().template get_info<sycl::info::device::max_mem_alloc_size>()) {
    memory::detail::releaseUSM(count, q);
    throw std::length_error("sLineGraph: the s-line graph (" + std::to_string(edges) + " edges) does not fit in device memory");
  }
  uint32_t* buf = memory::detail::memoryAlloc<uint32_t, memory::space::device>(std::max<size_t>(3 * edges, 1), q);
  operators::overlap::hyperedges(
      H,
      s,
      [=](uint32_t f, uint32_t e, uint32_t c) {
        const auto slot = sycl::atomic_ref<unsigned long long, sycl::memory_order::relaxed, sycl::memory_scope::device>(*count).fetch_add(1ull);
        buf[3 * slot] = f;
        buf[3 * slot + 1] = e;
        buf[3 * slot + 2] = c;
        return false;
      },
      operators::overlap::pairs::upper,
      ws)
      .waitAndThrow();
  std::vector<uint32_t> host(3 * edges);
  if (edges > 0) { q.copy(buf, host.data(), host.size()).wait(); }
  memory::detail::releaseUSM(buf, q);
  memory::detail::releaseUSM(count, q);
  std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> out(edges);
  for (size_t i = 0; i < edges; ++i) { out[i] = {host[3 * i], host[3 * i + 1], host[3 * i + 2]}; }
  return out;
}

} // namespace algorithms
} // namespace sygraph
