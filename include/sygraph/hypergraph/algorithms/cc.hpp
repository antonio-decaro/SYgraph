/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include <sygraph/frontier/frontier.hpp>
#include <sygraph/hypergraph/expand.hpp>
#include <sygraph/operators/advance/advance.hpp>
#include <sygraph/sync/atomics.hpp>
#include <sygraph/utils/memory.hpp>

namespace sygraph {
namespace hypergraph {
namespace algorithms {

/**
 * @brief Connected components of a hypergraph by label propagation.
 *
 * Two vertices are connected when a chain of hyperedges links them. Every vertex starts with its own id as its label;
 * labels flow vertex -> hyperedge -> vertex with an atomic maximum until nothing changes. Every vertex and hyperedge
 * ends up with the largest vertex id of its component. A hyperedge with no pins gets `unlabeled()`.
 *
 * @code
 * sygraph::hypergraph::algorithms::CC cc{H};
 * cc.init();
 * cc.run();
 * auto labels = cc.getVertexLabels();
 * @endcode
 */
template<typename HypergraphT>
class CC {
  using vertex_t = typename HypergraphT::vertex_t;

public:
  explicit CC(HypergraphT& H) : _h(H) {}

  ~CC() { release(); }

  CC(const CC&) = delete;
  CC& operator=(const CC&) = delete;

  /// @brief The label of a hyperedge with no pins.
  static constexpr vertex_t unlabeled() { return static_cast<vertex_t>(-1); }

  /// @brief Allocates the label arrays.
  void init() {
    release();
    auto& q = _h.getQueue();
    _vlabel = memory::detail::memoryAlloc<vertex_t, memory::space::device>(_h.getVertexCount(), q);
    _elabel = memory::detail::memoryAlloc<vertex_t, memory::space::device>(_h.getHyperedgeCount(), q);
  }

  /// @brief Runs the propagation. Returns the number of vertex -> vertex rounds.
  size_t run() {
    if (_vlabel == nullptr) { throw std::runtime_error("CC instance not initialized"); }
    auto& q = _h.getQueue();
    using fv = frontier::frontier_view;
    using ft = frontier::frontier_type;
    using lb = operators::load_balancer;

    vertex_t* vlabel = _vlabel;
    vertex_t* elabel = _elabel;
    const size_t n = _h.getVertexCount();
    const size_t m = _h.getHyperedgeCount();
    if (n > 0) {
      q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { vlabel[i] = static_cast<vertex_t>(i[0]); }).wait();
    }
    if (m > 0) { q.fill(elabel, vertex_t{0}, m).wait(); }

    auto to_hyperedge = [=](auto v, auto e, auto, auto) -> bool {
      vertex_t l = sync::load(vlabel + v);
      return sync::max(elabel + e, l) < l;
    };
    auto to_vertex = [=](auto e, auto v, auto, auto) -> bool {
      vertex_t l = sync::load(elabel + e);
      return sync::max(vlabel + v, l) < l;
    };

    auto vin = frontier::makeFrontier<fv::vertex, ft::mlb>(q, _h.vertices());
    auto vout = frontier::makeFrontier<fv::vertex, ft::mlb>(q, _h.vertices());
    auto ef = frontier::makeFrontier<fv::vertex, ft::mlb>(q, _h.hyperedges());

    // First round: every vertex is active. The operators take rvalue functors, hence the copies.
    auto first_hop = to_hyperedge;
    auto second_hop = to_vertex;
    operators::advance::vertices<lb::workgroup_mapped, fv::vertex>(_h.vertices(), ef, std::move(first_hop)).waitAndThrow();
    operators::advance::frontier<lb::workgroup_mapped, fv::vertex, fv::vertex>(_h.hyperedges(), ef, vin, std::move(second_hop)).waitAndThrow();
    ef.clear();

    size_t rounds = 1;
    while (!vin.empty()) {
      expand(_h, vin, ef, vout, to_hyperedge, to_vertex);
      frontier::swap(vin, vout);
      vout.clear();
      ++rounds;
    }

    if (m > 0) {
      auto csc = _h.hyperedges().getDeviceGraph();
      q.parallel_for(sycl::range<1>(m), [=](sycl::id<1> e) {
         if (csc.getDegree(static_cast<vertex_t>(e[0])) == 0) { elabel[e] = unlabeled(); }
       }).wait();
    }
    return rounds;
  }

  /// @brief Component label of every vertex.
  std::vector<vertex_t> getVertexLabels() const { return copy(_vlabel, _h.getVertexCount()); }

  /// @brief Component label of every hyperedge, or unlabeled() for hyperedges with no pins.
  std::vector<vertex_t> getHyperedgeLabels() const { return copy(_elabel, _h.getHyperedgeCount()); }

private:
  std::vector<vertex_t> copy(const vertex_t* src, size_t n) const {
    if (src == nullptr) { throw std::runtime_error("CC instance not initialized"); }
    std::vector<vertex_t> out(n);
    if (n > 0) { _h.getQueue().copy(src, out.data(), n).wait(); }
    return out;
  }

  void release() {
    memory::detail::releaseUSM(_vlabel, _h.getQueue());
    memory::detail::releaseUSM(_elabel, _h.getQueue());
  }

  HypergraphT& _h;
  vertex_t* _vlabel = nullptr;
  vertex_t* _elabel = nullptr;
};

} // namespace algorithms
} // namespace hypergraph
} // namespace sygraph
