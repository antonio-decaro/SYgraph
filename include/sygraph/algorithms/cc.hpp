/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <sygraph/frontier/frontier.hpp>
#include <sygraph/graph/graph.hpp>
#include <sygraph/operators/advance/advance.hpp>
#include <sygraph/operators/for/for.hpp>
#include <sygraph/sync/atomics.hpp>
#include <sygraph/utils/counters.hpp>
#include <sygraph/utils/memory.hpp>
#include <sygraph/utils/profiler.hpp>
#include <utility>
#include <vector>

/**
 * @namespace sygraph
 * @brief Namespace for the SYgraph library.
 *
 * The sygraph namespace contains classes and functions for graph algorithms and data structures.
 */
namespace sygraph {
namespace algorithms {
namespace detail {
/**
 * @brief Device state of a Connected Components (CC) run.
 *
 * The CCInstance struct encapsulates the necessary data for performing the CC algorithm on a graph.
 * It stores the graph, the source vertex, and the array of component labels.
 */
template<typename GraphType>
struct CCInstance {
  using vertex_t = typename GraphType::vertex_t;
  using edge_t = typename GraphType::edge_t;

  GraphType& G;     /**< The graph on which the CC algorithm will be performed. */
  vertex_t source;  /**< The source vertex for the CC algorithm. */
  vertex_t* labels; /**< Array to store the labels of each vertex in the graph during the CC traversal. */

  /**
   * @brief Constructs a CCInstance object.
   *
   * @param G The graph on which the CC algorithm will be performed.
   * @param source The source vertex for the CC algorithm.
   */
  CCInstance(GraphType& G, vertex_t source) : G(G), source(source) {
    sycl::queue& queue = G.getQueue();
    size_t size = G.getVertexCount();

    labels = memory::detail::memoryAlloc<vertex_t, memory::space::device>(size, queue);
    queue.fill(labels, static_cast<vertex_t>(-1), size).wait();
  }

  /**
   * @brief Destroys the CCInstance object and frees the allocated memory.
   */
  ~CCInstance() { memory::detail::releaseUSM(labels, G.getQueue()); }
};
} // namespace detail

/**
 * @brief Connected Components (CC) by label propagation.
 *
 * Every vertex starts with its own id as its label. Labels propagate along the edges with an atomic maximum until no
 * label changes, so every vertex ends up labelled with the largest vertex id of its component. Meant for undirected
 * graphs: on a directed graph, labels only flow along the edge direction.
 *
 * @code
 * sygraph::algorithms::CC cc{G};
 * cc.init(0);
 * cc.run();
 * auto labels = cc.getLabels();
 * @endcode
 *
 * @tparam GraphType The type of the graph on which the CC algorithm will be performed.
 */
template<typename GraphType> // TODO: Implement the getParents method.
class CC {
  using vertex_t = typename GraphType::vertex_t;
  using edge_t = typename GraphType::edge_t;

public:
  /**
   * @brief Constructs a CC object.
   * @param g The graph to analyse. It must outlive this object.
   */
  CC(GraphType& g) : _g(g) {};

  /**
   * @brief Allocates and initializes the device state.
   *
   * @param source Seeds the initial frontier. Every vertex takes part in the propagation, so the result does not depend
   *               on it.
   */
  void init(vertex_t source) { _instance = std::make_unique<detail::CCInstance<GraphType>>(_g, source); }

  /**
   * @brief Frees the device state.
   */
  void reset() { _instance.reset(); }

  /**
   * @brief Runs the CC algorithm. Blocks until it completes.
   *
   * @tparam EnableProfiling Unused; profiling is controlled by the `ENABLE_PROFILING` macro.
   * @throws std::runtime_error if the CC instance is not initialized.
   */
  template<bool EnableProfiling = false>
  void run() {
    if (!_instance) { throw std::runtime_error("CC instance not initialized"); }

    auto& G = _instance->G;
    auto& source = _instance->source;
    auto& labels = _instance->labels;

    sycl::queue& queue = G.getQueue();

    using load_balance_t = sygraph::operators::load_balancer;
    using direction_t = sygraph::operators::direction;
    using frontier_view_t = sygraph::frontier::frontier_view;
    using frontier_impl_t = sygraph::frontier::frontier_type;

    auto in_frontier = sygraph::frontier::makeFrontier<frontier_view_t::vertex, frontier_impl_t::mlb>(queue, G);
    auto out_frontier = sygraph::frontier::makeFrontier<frontier_view_t::vertex, frontier_impl_t::mlb>(queue, G);

    queue
        .submit([&](sycl::handler& cgh) {
          cgh.parallel_for(sycl::range<1>(G.getVertexCount()), [=](sycl::item<1> item) {
            vertex_t i = item.get_id();
            labels[i] = i;
          });
        })
        .wait();

    in_frontier.insert(source);

    size_t size = G.getVertexCount();
    int iter = 0;

    auto e1 = sygraph::operators::advance::vertices<load_balance_t::workgroup_mapped, frontier_view_t::vertex>(
        G, in_frontier, [=](auto src, auto dst, auto edge, auto weight) -> bool {
          // Atomic max: a plain load/compare/store lets a smaller label overwrite a larger one.
          vertex_t src_label = sygraph::sync::load(&labels[src]);
          return sygraph::sync::max(&labels[dst], src_label) < src_label;
        });
    sygraph::Counters::label("init", 0);
    e1.waitAndThrow();

    // TODO: Add automatic load_balancing for the type of graph.
    while (!in_frontier.empty()) {
      auto e1 = sygraph::operators::advance::frontier<load_balance_t::workgroup_mapped, frontier_view_t::vertex, frontier_view_t::vertex>(
          G, in_frontier, out_frontier, [=](auto src, auto dst, auto edge, auto weight) -> bool {
            vertex_t src_label = sygraph::sync::load(&labels[src]);
            return sygraph::sync::max(&labels[dst], src_label) < src_label;
          });
      sygraph::Counters::label("advance", iter);
      e1.waitAndThrow();

      sygraph::Profiler::addEvent(e1, "advance");

      sygraph::frontier::swap(in_frontier, out_frontier);
      out_frontier.clear();
      iter++;
    }
  }

  /**
   * @brief Returns the component label of every vertex.
   *
   * Vertices in the same connected component share a label: the largest vertex id of the component.
   *
   * @return A vector with the label of each vertex.
   */
  std::vector<vertex_t> getLabels() const {
    if (!_instance) { throw std::runtime_error("CC instance not initialized"); }
    std::vector<vertex_t> labels(_instance->G.getVertexCount());
    _instance->G.getQueue().copy(_instance->labels, labels.data(), labels.size()).wait();
    return labels;
  }

private:
  GraphType& _g;
  std::unique_ptr<detail::CCInstance<GraphType>> _instance;
};

/**
 * @brief Connected components of a hypergraph by label propagation.
 *
 * Two vertices are connected when a chain of hyperedges links them. Every vertex starts with its own id as its label;
 * labels flow vertex -> hyperedge -> vertex with an atomic maximum until nothing changes. Every vertex and hyperedge
 * ends up with the largest vertex id of its component. A hyperedge with no pins gets `unlabeled()`.
 *
 * @code
 * sygraph::algorithms::HypergraphCC cc{H};
 * cc.init();
 * cc.run();
 * auto labels = cc.getVertexLabels();
 * @endcode
 */
template<typename HypergraphT>
class HypergraphCC {
  using vertex_t = typename HypergraphT::vertex_t;

public:
  explicit HypergraphCC(HypergraphT& H) : _h(H) {}

  ~HypergraphCC() { release(); }

  HypergraphCC(const HypergraphCC&) = delete;
  HypergraphCC& operator=(const HypergraphCC&) = delete;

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
    if (_vlabel == nullptr) { throw std::runtime_error("HypergraphCC instance not initialized"); }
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
    auto e = operators::advance::vertices<lb::workgroup_mapped, fv::vertex>(_h.vertices(), ef, decltype(to_hyperedge){to_hyperedge});
    sygraph::Counters::label("init_to_hyperedges", 0);
    e.waitAndThrow();
    sygraph::Profiler::addEvent(e, "advance_to_hyperedges");
    e = operators::advance::frontier<lb::workgroup_mapped, fv::vertex, fv::vertex>(_h.hyperedges(), ef, vin, decltype(to_vertex){to_vertex});
    sygraph::Counters::label("init_to_vertices", 0);
    e.waitAndThrow();
    sygraph::Profiler::addEvent(e, "advance_to_vertices");
    ef.clear();

    size_t rounds = 1;
    while (!vin.empty()) {
      e = operators::advance::frontier<lb::workgroup_mapped, fv::vertex, fv::vertex>(_h.vertices(), vin, ef, decltype(to_hyperedge){to_hyperedge});
      sygraph::Counters::label("to_hyperedges", rounds);
      e.waitAndThrow();
      sygraph::Profiler::addEvent(e, "advance_to_hyperedges");
      e = operators::advance::frontier<lb::workgroup_mapped, fv::vertex, fv::vertex>(_h.hyperedges(), ef, vout, decltype(to_vertex){to_vertex});
      sygraph::Counters::label("to_vertices", rounds);
      e.waitAndThrow();
      sygraph::Profiler::addEvent(e, "advance_to_vertices");
      ef.clear();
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
    if (src == nullptr) { throw std::runtime_error("HypergraphCC instance not initialized"); }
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
} // namespace sygraph
