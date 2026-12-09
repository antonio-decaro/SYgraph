/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include <sygraph/utils/memory.hpp>

namespace sygraph {
namespace hypergraph {
namespace algorithms {

/**
 * @brief PageRank on a hypergraph, as a random walk vertex -> hyperedge -> vertex.
 *
 * A walker on vertex v picks one of its hyperedges e with probability w(e) / d_w(v), where d_w(v) is the sum of the
 * weights of the hyperedges of v (w = 1 when the hypergraph has no hyperedge weights), then moves to a vertex of e
 * picked uniformly. Per iteration:
 *
 *   e_rank[e] = w(e) * sum_{v in e} rank[v] / d_w(v) / |e|
 *   rank'[v]  = (1 - d) / n + d * sum_{e ni v} e_rank[e] + d * dangling / n
 *
 * where dangling is the rank of the vertices with d_w(v) = 0. Both steps are gathers on the CSR (vertex side) and the
 * CSC (hyperedge side), so no atomics are needed. Stops when the L1 change drops below the tolerance or after
 * `max_iterations`.
 *
 * @code
 * sygraph::hypergraph::algorithms::PR pr{H};
 * pr.init();
 * pr.run();
 * auto ranks = pr.getRanks();
 * @endcode
 */
template<typename HypergraphT, typename RankT = float>
class PR {
  using vertex_t = typename HypergraphT::vertex_t;
  using weight_t = typename HypergraphT::weight_t;

public:
  explicit PR(HypergraphT& H) : _h(H) {}

  ~PR() { release(); }

  PR(const PR&) = delete;
  PR& operator=(const PR&) = delete;

  /// @brief Allocates the device state and sets every rank to 1 / n.
  void init(RankT damping = RankT(0.85), RankT tolerance = RankT(1e-6), size_t max_iterations = 100) {
    if (_h.getVertexCount() == 0) { throw std::invalid_argument("PageRank on an empty hypergraph"); }
    release();
    _damping = damping;
    _tolerance = tolerance;
    _max_iterations = max_iterations;
    auto& q = _h.getQueue();
    const size_t n = _h.getVertexCount();
    const size_t m = _h.getHyperedgeCount();
    _rank = memory::detail::memoryAlloc<RankT, memory::space::device>(n, q);
    _next = memory::detail::memoryAlloc<RankT, memory::space::device>(n, q);
    _degree = memory::detail::memoryAlloc<RankT, memory::space::device>(n, q);
    _erank = memory::detail::memoryAlloc<RankT, memory::space::device>(m > 0 ? m : 1, q);
    _scalars = memory::detail::memoryAlloc<RankT, memory::space::shared>(2, q);
    q.fill(_rank, RankT(1) / static_cast<RankT>(n), n).wait();

    // Weighted vertex degree d_w(v).
    auto csr = _h.vertices().getDeviceGraph();
    const weight_t* hw = _h.getHyperedgeWeights();
    RankT* degree = _degree;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
       auto v = static_cast<vertex_t>(i[0]);
       RankT sum = 0;
       for (auto it = csr.begin(v); it != csr.end(v); ++it) { sum += hw ? static_cast<RankT>(hw[*it]) : RankT(1); }
       degree[v] = sum;
     }).wait();
  }

  /// @brief Iterates until convergence. Returns the number of iterations.
  size_t run() {
    if (_rank == nullptr) { throw std::runtime_error("PR instance not initialized"); }
    auto& q = _h.getQueue();
    const size_t n = _h.getVertexCount();
    const size_t m = _h.getHyperedgeCount();
    auto csr = _h.vertices().getDeviceGraph();
    auto csc = _h.hyperedges().getDeviceGraph();
    const weight_t* hw = _h.getHyperedgeWeights();
    const RankT d = _damping;
    const RankT inv_n = RankT(1) / static_cast<RankT>(n);
    RankT* degree = _degree;
    RankT* erank = _erank;
    RankT* dangling = _scalars;
    RankT* delta = _scalars + 1;

    size_t iter = 0;
    while (iter < _max_iterations) {
      RankT* rank = _rank;
      RankT* next = _next;
      *dangling = 0;
      *delta = 0;

      q.submit([&](sycl::handler& cgh) {
         cgh.parallel_for(sycl::range<1>(n), sycl::reduction(dangling, sycl::plus<RankT>()), [=](sycl::id<1> i, auto& sum) {
           if (degree[i] == RankT(0)) { sum += rank[i]; }
         });
       }).wait();

      if (m > 0) {
        q.parallel_for(sycl::range<1>(m), [=](sycl::id<1> i) {
           auto e = static_cast<vertex_t>(i[0]);
           size_t card = csc.getDegree(e);
           RankT sum = 0;
           for (auto it = csc.begin(e); it != csc.end(e); ++it) {
             if (degree[*it] > RankT(0)) { sum += rank[*it] / degree[*it]; }
           }
           RankT w = hw ? static_cast<RankT>(hw[e]) : RankT(1);
           erank[e] = card > 0 ? w * sum / static_cast<RankT>(card) : RankT(0);
         }).wait();
      }

      const RankT base = (RankT(1) - d) * inv_n + d * (*dangling) * inv_n;
      q.submit([&](sycl::handler& cgh) {
         cgh.parallel_for(sycl::range<1>(n), sycl::reduction(delta, sycl::plus<RankT>()), [=](sycl::id<1> i, auto& diff) {
           auto v = static_cast<vertex_t>(i[0]);
           RankT sum = 0;
           for (auto it = csr.begin(v); it != csr.end(v); ++it) { sum += erank[*it]; }
           RankT r = base + d * sum;
           next[v] = r;
           diff += sycl::fabs(r - rank[v]);
         });
       }).wait();

      std::swap(_rank, _next);
      ++iter;
      if (*delta < _tolerance) { break; }
    }
    return iter;
  }

  /// @brief The rank of every vertex. Ranks sum to 1.
  std::vector<RankT> getRanks() const {
    if (_rank == nullptr) { throw std::runtime_error("PR instance not initialized"); }
    std::vector<RankT> out(_h.getVertexCount());
    _h.getQueue().copy(_rank, out.data(), out.size()).wait();
    return out;
  }

private:
  void release() {
    auto& q = _h.getQueue();
    memory::detail::releaseUSM(_rank, q);
    memory::detail::releaseUSM(_next, q);
    memory::detail::releaseUSM(_degree, q);
    memory::detail::releaseUSM(_erank, q);
    memory::detail::releaseUSM(_scalars, q);
  }

  HypergraphT& _h;
  RankT _damping = RankT(0.85);
  RankT _tolerance = RankT(1e-6);
  size_t _max_iterations = 100;
  RankT* _rank = nullptr;
  RankT* _next = nullptr;
  RankT* _degree = nullptr;
  RankT* _erank = nullptr;
  RankT* _scalars = nullptr; // [dangling, delta], shared USM
};

} // namespace algorithms
} // namespace hypergraph
} // namespace sygraph
