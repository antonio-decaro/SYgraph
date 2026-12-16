/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>
#include <sygraph/frontier/frontier.hpp>
#include <sygraph/graph/graph.hpp>
#include <sygraph/operators/advance/advance.hpp>
#include <sygraph/operators/config.hpp>
#include <sygraph/operators/filter/filter.hpp>
#include <sygraph/operators/for/for.hpp>
#include <sygraph/sync/atomics.hpp>
#include <sygraph/utils/counters.hpp>
#include <sygraph/utils/profiler.hpp>
#include <vector>


namespace sygraph {
namespace algorithms {
namespace detail {

template<typename GraphType>
struct SSSPInstance {
  using vertex_t = typename GraphType::vertex_t;
  using edge_t = typename GraphType::edge_t;
  using weight_t = typename GraphType::weight_t;

  /// Distance of the vertices that cannot be reached from the source.
  static constexpr weight_t unreachable = std::numeric_limits<weight_t>::max();

  GraphType& G;
  vertex_t source;
  weight_t* distances;
  vertex_t* parents;
  int* visited;

  SSSPInstance(GraphType& G, vertex_t source) : G(G), source(source) {
    sycl::queue& queue = G.getQueue();
    size_t size = G.getVertexCount();

    distances = memory::detail::memoryAlloc<weight_t, memory::space::device>(size, queue);
    queue.fill(distances, unreachable, size).wait();
    queue.fill(&distances[source], static_cast<weight_t>(0), 1).wait();

    parents = memory::detail::memoryAlloc<vertex_t, memory::space::device>(size, queue);
    queue.fill(parents, static_cast<vertex_t>(-1), size).wait();

    visited = memory::detail::memoryAlloc<int, memory::space::device>(size, queue);
    queue.fill(visited, -1, size).wait();
  }

  size_t getVisitedVertices() const {
    size_t vertex_count = G.getVertexCount();
    size_t visited_nodes = 0;
    auto& queue = G.getQueue();
    std::vector<weight_t> dists(vertex_count);
    queue.copy(distances, dists.data(), vertex_count).wait();

    for (size_t i = 0; i < G.getVertexCount(); i++) {
      if (dists[i] != unreachable) { visited_nodes++; }
    }
    return visited_nodes;
  }

  size_t getVisitedEdges() const {
    size_t vertex_count = G.getVertexCount();
    size_t visited_edges = 0;
    auto& queue = G.getQueue();
    std::vector<weight_t> dists(vertex_count);
    queue.copy(distances, dists.data(), vertex_count).wait();

    for (size_t i = 0; i < G.getVertexCount(); i++) {
      if (dists[i] != unreachable) { visited_edges += G.getDegree(i); }
    }
    return visited_edges;
  }

  ~SSSPInstance() {
    sycl::queue& queue = G.getQueue();
    memory::detail::releaseUSM(distances, queue);
    memory::detail::releaseUSM(parents, queue);
    memory::detail::releaseUSM(visited, queue);
  }
};
} // namespace detail


/**
 * @class SSSP
 * @brief Base class of the single-source shortest path algorithms: SSSP_BellmanFord and SSSP_DeltaStepping.
 *
 * It owns the per-source state and the accessors to the result; the subclasses implement run(). Edge weights should be
 * non-negative. Distances have the graph's weight type; unreachable vertices hold unreachable().
 *
 * @code
 * sygraph::algorithms::SSSP_BellmanFord sssp{G};                    // or SSSP_DeltaStepping sssp{G, delta};
 * sssp.init(source);
 * sssp.run();
 * auto dist = sssp.getDistances();
 * @endcode
 *
 * Code that chooses the algorithm at run time can hold either through a `std::unique_ptr<SSSP<GraphType>>`.
 *
 * @tparam GraphType The type of the graph on which the SSSP algorithm will be executed.
 */
template<typename GraphType>
class SSSP {
protected:
  using vertex_t = typename GraphType::vertex_t;
  using edge_t = typename GraphType::edge_t;
  using weight_t = typename GraphType::weight_t;

public:
  /**
   * @brief Constructor to initialize the SSSP algorithm with a given graph.
   *
   * @param g Reference to the graph on which the SSSP algorithm will be executed. It must outlive this object.
   */
  explicit SSSP(GraphType& g) : _g(g) {}

  virtual ~SSSP() = default;

  /**
   * @brief Prepares a run from `source`: every distance is set to unreachable(), the source's to 0.
   *
   * @param source The source vertex from which to start the SSSP algorithm.
   */
  void init(vertex_t source) { _instance = std::make_unique<detail::SSSPInstance<GraphType>>(_g, source); }

  /**
   * @brief Releases the per-source state; init() must be called again before run().
   */
  void reset() { _instance.reset(); }

  /**
   * @brief Computes the distances from the source given to init().
   *
   * @throws std::runtime_error if init() was not called.
   */
  virtual void run() = 0;

  /**
   * @brief Returns the distance from the source to a vertex, or `unreachable()` if the vertex cannot be reached.
   */
  weight_t getDistance(size_t vertex) const {
    weight_t distance;
    _instance->G.getQueue().copy(_instance->distances + vertex, &distance, 1).wait();
    return distance;
  }

  /**
   * @brief Returns the distances from the source to all vertices; unreachable vertices hold `unreachable()`.
   */
  std::vector<weight_t> getDistances() const {
    std::vector<weight_t> distances(_instance->G.getVertexCount());
    _instance->G.getQueue().copy(_instance->distances, distances.data(), distances.size()).wait();
    return distances;
  }

  /**
   * @brief The distance reported for vertices that cannot be reached from the source.
   */
  static constexpr weight_t unreachable() { return detail::SSSPInstance<GraphType>::unreachable; }

  /**
   * @brief Not implemented yet.
   * @throws std::runtime_error always.
   */
  vertex_t getParents(size_t vertex) const {
    throw std::runtime_error("Not implemented");
    return 0;
  }

protected:
  /// @brief Throws if init() was not called.
  void checkInitialized() const {
    if (!_instance) { throw std::runtime_error("SSSP instance not initialized"); }
  }

  /// Sparse frontiers pay off on graphs with a low average degree (road networks): many iterations, few vertices each.
  bool useSparseFrontier() const {
    const auto& G = _instance->G;
    const double average_degree = static_cast<double>(G.getEdgeCount()) / static_cast<double>(std::max<size_t>(1, G.getVertexCount()));
    return average_degree < sygraph::operators::automatic_degree_threshold;
  }

  GraphType& _g;
  std::unique_ptr<detail::SSSPInstance<GraphType>> _instance;
};

/**
 * @class SSSP_BellmanFord
 * @brief SSSP by a frontier-based, label-correcting algorithm (parallel Bellman-Ford).
 *
 * Each iteration relaxes the out-edges of the vertices whose distance improved, with an atomic minimum; the improved
 * vertices form the next frontier. On graphs with an average degree below 8 the frontiers are sparse, otherwise MLB
 * frontiers deduplicated by a filter.
 *
 * @code
 * sygraph::algorithms::SSSP_BellmanFord sssp{G};
 * sssp.init(source);
 * sssp.run();
 * @endcode
 *
 * @tparam GraphType The type of the graph on which the SSSP algorithm will be executed.
 */
template<typename GraphType>
class SSSP_BellmanFord : public SSSP<GraphType> {
  using typename SSSP<GraphType>::weight_t;

public:
  explicit SSSP_BellmanFord(GraphType& g) : SSSP<GraphType>(g) {}

  /**
   * @brief Runs Bellman-Ford from the source given to init().
   * @throws std::runtime_error if init() was not called.
   */
  void run() override {
    this->checkInitialized();
    if (this->useSparseFrontier()) {
      runSparse();
    } else {
      runMLB();
    }
  }

private:
  /**
   * Relaxation over MLB frontiers: the advance writes the improved vertices to the output frontier, and a filter copies
   * them to the input frontier, once each per iteration.
   */
  void runMLB() {
    auto& G = this->_instance->G;
    auto& source = this->_instance->source;
    auto& distances = this->_instance->distances;
    auto& parents = this->_instance->parents;
    auto& visited = this->_instance->visited;

    sycl::queue& queue = G.getQueue();

    using load_balance_t = sygraph::operators::load_balancer;
    using direction_t = sygraph::operators::direction;
    using frontier_view_t = sygraph::frontier::frontier_view;
    using frontier_impl_t = sygraph::frontier::frontier_type;

    auto in_frontier = sygraph::frontier::makeFrontier<frontier_view_t::vertex, frontier_impl_t::mlb>(queue, G);
    auto out_frontier = sygraph::frontier::makeFrontier<frontier_view_t::vertex, frontier_impl_t::mlb>(queue, G);

    size_t size = G.getVertexCount();

    int iter = 0;
    in_frontier.insert(source);

    while (!in_frontier.empty()) {
      auto e1 = sygraph::operators::advance::
          frontier<load_balance_t::workgroup_mapped, sygraph::frontier::frontier_view::vertex, sygraph::frontier::frontier_view::vertex>(
              G, in_frontier, out_frontier, [=](auto src, auto dst, auto edge, auto weight) -> bool {
                weight_t source_distance = sygraph::sync::load(&distances[src]);
                weight_t distance_to_neighbor = source_distance + weight;

                // Check if the destination node has been claimed as someone's child
                weight_t recover_distance = sygraph::sync::load(&distances[dst]);
                recover_distance = sygraph::sync::min(&(distances[dst]), &distance_to_neighbor);

                return (distance_to_neighbor < recover_distance);
              });
      sygraph::Counters::label("advance", iter);
      e1.wait();

      auto e2 = sygraph::operators::filter::external(G, out_frontier, in_frontier, [=](auto vertex) -> bool {
        if (visited[vertex] == iter) return false;
        visited[vertex] = iter;
        return true;
      });
      sygraph::Counters::label("filter", iter);
      e2.wait();

      sygraph::Profiler::addEvent(e1, "advance");
      sygraph::Profiler::addEvent(e2, "filter");

      out_frontier.clear();
      iter++;
    }
    if constexpr (sygraph::profiling_enabled) { sygraph::Profiler::addVisitedEdges(this->_instance->getVisitedEdges()); }
  }

  /**
   * Relaxation over sparse frontiers: each iteration costs time proportional to the frontier. The sparse frontier keeps
   * each vertex once, so the vertices improved by several edges need no extra filter step. The advance reads the
   * frontier's size on the device; on an in-order queue the only host synchronisation per iteration is the loop
   * condition.
   */
  void runSparse() {
    using sygraph::frontier::frontier_type;
    using sygraph::frontier::frontier_view;
    auto& G = this->_instance->G;
    auto distances = this->_instance->distances;
    sycl::queue& queue = G.getQueue();
    // Waiting for each command is only needed when the queue does not order them.
    const bool wait_each = !queue.is_in_order();

    auto in_frontier = sygraph::frontier::makeFrontier<frontier_view::vertex, frontier_type::sparse>(queue, G);
    auto out_frontier = sygraph::frontier::makeFrontier<frontier_view::vertex, frontier_type::sparse>(queue, G);
    in_frontier.insert(this->_instance->source);

    size_t iter = 0;
    while (!in_frontier.empty()) {
      auto e = sygraph::operators::advance::frontier<sygraph::operators::load_balancer::automatic, frontier_view::vertex, frontier_view::vertex>(
          G,
          in_frontier,
          out_frontier,
          [=](auto src, auto dst, auto edge, auto weight) -> bool {
            weight_t distance_to_neighbor = sygraph::sync::load(&distances[src]) + weight;
            return distance_to_neighbor < sygraph::sync::min(&distances[dst], &distance_to_neighbor);
          },
          sygraph::frontier::size::infer_from_device);
      sygraph::Counters::label("advance", iter);
      if (wait_each) { e.waitAndThrow(); }
      sygraph::Profiler::addEvent(e, "advance");
      sygraph::frontier::swap(in_frontier, out_frontier);
      auto clear_e = out_frontier.clearAsync();
      if (wait_each) { clear_e.waitAndThrow(); }
      iter++;
    }

    if constexpr (sygraph::profiling_enabled) { sygraph::Profiler::addVisitedEdges(this->_instance->getVisitedEdges()); }
  }
};

/**
 * @class SSSP_DeltaStepping
 * @brief SSSP by delta-stepping, near-far variant.
 *
 * Only the vertices whose distance is below the current threshold are relaxed; the others wait in a far pile. When no
 * vertex below the threshold is left, the threshold moves to the smallest distance of the far pile plus delta. It
 * relaxes fewer edges than Bellman-Ford when the weights vary; with unit weights Bellman-Ford already relaxes each
 * vertex once, so delta-stepping only adds the bucket bookkeeping.
 *
 * A small delta processes few vertices per bucket and needs many buckets; a large one approaches Bellman-Ford. A
 * common starting point is the average edge weight times the warp width, divided by the average degree.
 *
 * @code
 * sygraph::algorithms::SSSP_DeltaStepping sssp{G, 32};
 * sssp.init(source);
 * sssp.run();
 * @endcode
 *
 * @tparam GraphType The type of the graph on which the SSSP algorithm will be executed.
 */
template<typename GraphType>
class SSSP_DeltaStepping : public SSSP<GraphType> {
  using typename SSSP<GraphType>::weight_t;

public:
  /**
   * @param g The graph. It must outlive this object.
   * @param delta The bucket width, greater than 0.
   * @throws std::invalid_argument if `delta` is not greater than 0.
   */
  SSSP_DeltaStepping(GraphType& g, weight_t delta) : SSSP<GraphType>(g) { setDelta(delta); }

  /**
   * @brief Changes the bucket width used by the next run().
   * @throws std::invalid_argument if `delta` is not greater than 0.
   */
  void setDelta(weight_t delta) {
    if (!(delta > static_cast<weight_t>(0))) { throw std::invalid_argument("SSSP delta-stepping needs a delta greater than 0"); }
    _delta = delta;
  }

  /// @brief Returns the bucket width.
  weight_t getDelta() const { return _delta; }

  /**
   * @brief Runs delta-stepping from the source given to init().
   * @throws std::runtime_error if init() was not called.
   */
  void run() override {
    this->checkInitialized();
    if (this->useSparseFrontier()) {
      runDeltaStepping<sygraph::frontier::frontier_type::sparse>();
    } else {
      runDeltaStepping<sygraph::frontier::frontier_type::mlb>();
    }
  }

private:
  /// Returns `a + delta`, or unreachable() if the sum would not fit.
  static weight_t addDelta(weight_t a, weight_t delta) {
    return a >= SSSP<GraphType>::unreachable() - delta ? SSSP<GraphType>::unreachable() : a + delta;
  }

  template<sygraph::frontier::frontier_type NearType>
  void runDeltaStepping() {
    const weight_t delta = _delta;
    using sygraph::frontier::frontier_type;
    using sygraph::frontier::frontier_view;
    namespace ops = sygraph::operators;
    auto& G = this->_instance->G;
    auto distances = this->_instance->distances;
    sycl::queue& queue = G.getQueue();
    // Waiting for each command is only needed when the queue does not order them.
    const bool wait_each = !queue.is_in_order();
    // A sparse input frontier lets the advance read its size on the device.
    constexpr auto expected_size
        = NearType == frontier_type::sparse ? sygraph::frontier::size::infer_from_device : sygraph::frontier::size::fetch_from_memory;

    auto near = sygraph::frontier::makeFrontier<frontier_view::vertex, NearType>(queue, G);
    auto near_out = sygraph::frontier::makeFrontier<frontier_view::vertex, NearType>(queue, G);
    auto far = sygraph::frontier::makeFrontier<frontier_view::vertex, frontier_type::sparse>(queue, G);
    auto far_next = sygraph::frontier::makeFrontier<frontier_view::vertex, frontier_type::sparse>(queue, G);
    near.insert(this->_instance->source);

    weight_t threshold = addDelta(static_cast<weight_t>(0), delta);
    size_t iter = 0;
    while (true) {
      // Relax the current bucket until no vertex below the threshold improves.
      while (!near.empty()) {
        auto far_dev = far.getDeviceFrontier();
        const weight_t limit = threshold;
        auto e = ops::advance::frontier<ops::load_balancer::automatic, frontier_view::vertex, frontier_view::vertex>(
            G,
            near,
            near_out,
            [=](auto src, auto dst, auto edge, auto weight) -> bool {
              weight_t distance_to_neighbor = sygraph::sync::load(&distances[src]) + weight;
              if (!(distance_to_neighbor < sygraph::sync::min(&distances[dst], &distance_to_neighbor))) { return false; }
              if (distance_to_neighbor < limit) { return true; }
              far_dev.insert(dst);
              return false;
            },
            expected_size);
        sygraph::Counters::label("advance", iter);
        if (wait_each) { e.waitAndThrow(); }
        sygraph::Profiler::addEvent(e, "advance");
        sygraph::frontier::swap(near, near_out);
        if constexpr (NearType == frontier_type::sparse) {
          auto clear_e = near_out.clearAsync();
          if (wait_each) { clear_e.waitAndThrow(); }
        } else {
          near_out.clear();
        }
        iter++;
      }

      if (far.empty()) { break; }
      // The next bucket starts at the smallest distance of the far pile, skipping the empty buckets.
      const weight_t settled = threshold;
      weight_t next = SSSP<GraphType>::unreachable();
      ops::compute::reduce<frontier_view::vertex, sycl::minimum<weight_t>>(G, far, next, [=](auto v, auto& acc) {
        const weight_t d = distances[v];
        if (d >= settled) { acc.combine(d); }
      }).waitAndThrow();
      // Only stale entries are left: every vertex is settled.
      if (next == SSSP<GraphType>::unreachable()) { break; }
      threshold = addDelta(next, delta);

      const weight_t limit = threshold;
      auto e = ops::filter::split(G, far, near, far_next, [=](auto v) { return distances[v] < limit; });
      sygraph::Counters::label("split", iter);
      if (wait_each) { e.waitAndThrow(); }
      sygraph::Profiler::addEvent(e, "split");
      sygraph::frontier::swap(far, far_next);
    }

    if constexpr (sygraph::profiling_enabled) { sygraph::Profiler::addVisitedEdges(this->_instance->getVisitedEdges()); }
  }

  weight_t _delta;
};

} // namespace algorithms
} // namespace sygraph
