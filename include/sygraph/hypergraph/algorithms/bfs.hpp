/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include <sycl/sycl.hpp>

#include <sygraph/frontier/frontier.hpp>
#include <sygraph/hypergraph/expand.hpp>
#include <sygraph/operators/advance/advance.hpp>
#include <sygraph/utils/memory.hpp>

namespace sygraph {
namespace hypergraph {
namespace algorithms {

/**
 * @brief Breadth-first search on a hypergraph.
 *
 * Level 0 is the source vertex. A hyperedge gets level k when one of its vertices at level k reaches it first, and its
 * other unvisited vertices get level k + 1. Unreached vertices and hyperedges keep `unreached()`.
 *
 * @code
 * sygraph::hypergraph::algorithms::BFS bfs{H};
 * bfs.init(source);
 * bfs.run();
 * auto levels = bfs.getVertexLevels();
 * @endcode
 */
template<typename HypergraphT>
class BFS {
  using vertex_t = typename HypergraphT::vertex_t;
  using level_t = uint32_t;

public:
  explicit BFS(HypergraphT& H) : _h(H) {}

  ~BFS() { release(); }

  BFS(const BFS&) = delete;
  BFS& operator=(const BFS&) = delete;

  /// @brief The level of vertices and hyperedges that the search did not reach.
  static constexpr level_t unreached() { return UINT32_MAX; }

  /// @brief Allocates the level arrays and sets the source.
  void init(vertex_t source) {
    if (source >= _h.getVertexCount()) { throw std::out_of_range("BFS source out of range"); }
    release();
    auto& q = _h.getQueue();
    _vlevel = memory::detail::memoryAlloc<level_t, memory::space::device>(_h.getVertexCount(), q);
    _elevel = memory::detail::memoryAlloc<level_t, memory::space::device>(_h.getHyperedgeCount(), q);
    q.fill(_vlevel, unreached(), _h.getVertexCount()).wait();
    if (_h.getHyperedgeCount() > 0) { q.fill(_elevel, unreached(), _h.getHyperedgeCount()).wait(); }
    q.fill(_vlevel + source, level_t{0}, 1).wait();
    _source = source;
  }

  /// @brief Runs the search. Returns the number of levels processed.
  size_t run() {
    if (_vlevel == nullptr) { throw std::runtime_error("BFS instance not initialized"); }
    auto& q = _h.getQueue();
    using fv = frontier::frontier_view;
    using ft = frontier::frontier_type;

    auto vin = frontier::makeFrontier<fv::vertex, ft::mlb>(q, _h.vertices());
    auto vout = frontier::makeFrontier<fv::vertex, ft::mlb>(q, _h.vertices());
    auto ef = frontier::makeFrontier<fv::vertex, ft::mlb>(q, _h.hyperedges());
    vin.insert(_source);

    level_t* vlevel = _vlevel;
    level_t* elevel = _elevel;
    level_t level = 0;
    while (!vin.empty()) {
      expand(
          _h,
          vin,
          ef,
          vout,
          [=](auto, auto e, auto, auto) -> bool { return claim(elevel + e, level); },
          [=](auto, auto v, auto, auto) -> bool { return claim(vlevel + v, level + 1); });
      frontier::swap(vin, vout);
      vout.clear();
      ++level;
    }
    return level;
  }

  /// @brief Level of every vertex, or unreached().
  std::vector<level_t> getVertexLevels() const { return copy(_vlevel, _h.getVertexCount()); }

  /// @brief Level of every hyperedge, or unreached().
  std::vector<level_t> getHyperedgeLevels() const { return copy(_elevel, _h.getHyperedgeCount()); }

private:
  // Sets *slot to value if it is still unreached; true for exactly one caller.
  static SYCL_EXTERNAL bool claim(level_t* slot, level_t value) {
    sycl::atomic_ref<level_t, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(*slot);
    level_t expected = unreached();
    return ref.compare_exchange_strong(expected, value);
  }

  std::vector<level_t> copy(const level_t* src, size_t n) const {
    if (src == nullptr) { throw std::runtime_error("BFS instance not initialized"); }
    std::vector<level_t> out(n);
    if (n > 0) { _h.getQueue().copy(src, out.data(), n).wait(); }
    return out;
  }

  void release() {
    memory::detail::releaseUSM(_vlevel, _h.getQueue());
    memory::detail::releaseUSM(_elevel, _h.getQueue());
  }

  HypergraphT& _h;
  vertex_t _source = 0;
  level_t* _vlevel = nullptr;
  level_t* _elevel = nullptr;
};

} // namespace algorithms
} // namespace hypergraph
} // namespace sygraph
