/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include <sygraph/frontier/frontier.hpp>
#include <sygraph/hypergraph/expand.hpp>
#include <sygraph/operators/advance/advance.hpp>
#include <sygraph/utils/memory.hpp>

namespace sygraph {
namespace hypergraph {
namespace algorithms {

/// @brief How each hop of the hypergraph BFS is advanced.
enum class bfs_direction {
  push,  ///< The frontier pushes to its neighbours.
  pull,  ///< Unvisited elements of the other side pull from the frontier (rectangular pull).
  hybrid ///< Per hop: pull when the frontier holds more than 1 / alpha of its side, push otherwise.
};

/**
 * @brief Breadth-first search on a hypergraph.
 *
 * Level 0 is the source vertex. A hyperedge gets level k when one of its vertices at level k reaches it first, and its
 * other unvisited vertices get level k + 1. Unreached vertices and hyperedges keep `unreached()`.
 *
 * Each level is two hops, vertices -> hyperedges and hyperedges -> vertices. A push hop runs the advance operator on
 * the side the frontier lives on; a pull hop lets the unvisited elements of the other side look for a neighbour in the
 * frontier, using the candidates overload of the advance operator. The levels do not depend on the direction.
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

  /**
   * @brief Runs the search. Returns the number of levels processed.
   *
   * @param direction Push, pull or hybrid (see bfs_direction).
   * @param alpha Hybrid only: a hop pulls when its frontier holds more than `side / alpha` elements.
   */
  size_t run(bfs_direction direction = bfs_direction::push, float alpha = 20.0f) {
    if (_vlevel == nullptr) { throw std::runtime_error("BFS instance not initialized"); }
    auto& q = _h.getQueue();
    using fv = frontier::frontier_view;
    using ft = frontier::frontier_type;
    using lb = operators::load_balancer;
    using dir = operators::direction;

    auto vin = frontier::makeFrontier<fv::vertex, ft::mlb>(q, _h.vertices());
    auto vout = frontier::makeFrontier<fv::vertex, ft::mlb>(q, _h.vertices());
    auto ef = frontier::makeFrontier<fv::vertex, ft::mlb>(q, _h.hyperedges());
    vin.insert(_source);
    _pull_hops = 0;

    level_t* vlevel = _vlevel;
    level_t* elevel = _elevel;
    level_t level = 0;

    if (direction == bfs_direction::push) {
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

    // Pull needs the unvisited elements of each side as candidates. A claim removes its element, in both directions.
    auto vcand = frontier::makeFrontier<fv::vertex, ft::mlb>(q, _h.vertices());
    auto ecand = frontier::makeFrontier<fv::vertex, ft::mlb>(q, _h.hyperedges());
    fillAll(vcand, _h.getVertexCount());
    fillAll(ecand, _h.getHyperedgeCount());
    vcand.remove(_source);
    auto vcand_dev = vcand.getDeviceFrontier();
    auto ecand_dev = ecand.getDeviceFrontier();

    auto pulls = [&](const auto& f, size_t side) {
      return direction == bfs_direction::pull || static_cast<float>(f.size()) > static_cast<float>(side) / alpha;
    };

    while (!vin.empty()) {
      auto to_hyperedge = [=](auto e, auto, auto, auto) -> bool { return claimAndRemove(elevel + e, level, ecand_dev, e); };
      auto to_vertex = [=](auto v, auto, auto, auto) -> bool { return claimAndRemove(vlevel + v, level + 1, vcand_dev, v); };

      if (pulls(vin, _h.getVertexCount())) {
        operators::advance::frontier<dir::pull, lb::workgroup_mapped, fv::vertex, fv::vertex>(_h.vertices(), vin, ecand, ef, std::move(to_hyperedge))
            .waitAndThrow();
        ++_pull_hops;
      } else {
        operators::advance::frontier<lb::workgroup_mapped, fv::vertex, fv::vertex>(
            _h.vertices(), vin, ef, [=](auto, auto e, auto, auto) -> bool { return claimAndRemove(elevel + e, level, ecand_dev, e); })
            .waitAndThrow();
      }

      if (pulls(ef, _h.getHyperedgeCount())) {
        operators::advance::frontier<dir::pull, lb::workgroup_mapped, fv::vertex, fv::vertex>(_h.hyperedges(), ef, vcand, vout, std::move(to_vertex))
            .waitAndThrow();
        ++_pull_hops;
      } else {
        operators::advance::frontier<lb::workgroup_mapped, fv::vertex, fv::vertex>(
            _h.hyperedges(), ef, vout, [=](auto, auto v, auto, auto) -> bool { return claimAndRemove(vlevel + v, level + 1, vcand_dev, v); })
            .waitAndThrow();
      }

      ef.clear();
      frontier::swap(vin, vout);
      vout.clear();
      ++level;
    }
    return level;
  }

  /// @brief Number of hops of the last run() that pulled.
  size_t getPullHopCount() const { return _pull_hops; }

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

  // As claim(), and also removes `id` from the candidates of later pull hops.
  template<typename CandidatesT>
  static SYCL_EXTERNAL bool claimAndRemove(level_t* slot, level_t value, const CandidatesT& candidates, uint32_t id) {
    if (!claim(slot, value)) { return false; }
    candidates.remove(id);
    return true;
  }

  template<typename FrontierT>
  void fillAll(FrontierT& f, size_t n) {
    if (n == 0) { return; }
    auto dev = f.getDeviceFrontier();
    _h.getQueue().parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { dev.insert(static_cast<uint32_t>(i[0])); }).wait();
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
  size_t _pull_hops = 0;
  level_t* _vlevel = nullptr;
  level_t* _elevel = nullptr;
};

} // namespace algorithms
} // namespace hypergraph
} // namespace sygraph
