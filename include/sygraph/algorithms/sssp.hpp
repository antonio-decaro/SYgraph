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
#include <type_traits>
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
 * @brief Single Source Shortest Path (SSSP) algorithm implementation for a given graph type.
 *
 * By default a frontier-based, label-correcting algorithm (parallel Bellman-Ford): each iteration relaxes the
 * out-edges of the vertices whose distance improved. With setDelta(), it runs delta-stepping instead (the near-far
 * variant): only the vertices whose distance is below the current threshold are relaxed, the others wait in a far
 * pile, and the threshold grows by delta when no vertex below it is left. Delta-stepping relaxes fewer edges when the
 * weights vary; with unit weights Bellman-Ford already relaxes each edge once per improvement, so it gains nothing.
 *
 * Edge weights should be non-negative. Distances have the graph's weight type; unreachable vertices hold
 * unreachable().
 *
 * @code
 * sygraph::algorithms::SSSP sssp{G};
 * sssp.setDelta(64); // optional: delta-stepping
 * sssp.init(source);
 * sssp.run();
 * auto dist = sssp.getDistances();
 * @endcode
 *
 * @tparam GraphType The type of the graph on which the SSSP algorithm will be executed.
 */
template<typename GraphType>
class SSSP {
  using vertex_t = typename GraphType::vertex_t;
  using edge_t = typename GraphType::edge_t;
  using weight_t = typename GraphType::weight_t;

public:
  /**
   * @brief Constructor to initialize the SSSP algorithm with a given graph.
   *
   * @param g Reference to the graph on which the SSSP algorithm will be executed. It must outlive this object.
   */
  SSSP(GraphType& g) : _g(g){};

  /**
   * @brief Selects the algorithm that run() executes: delta-stepping with bucket width `delta`, or Bellman-Ford when
   * `delta` is 0 (the default).
   *
   * A small delta processes few vertices per bucket and needs many buckets; a large one approaches Bellman-Ford. A
   * common starting point is the average edge weight times the warp width, divided by the average degree.
   *
   * @param delta The bucket width; 0 selects Bellman-Ford. Must not be negative.
   * @throws std::invalid_argument if `delta` is negative.
   */
  void setDelta(weight_t delta) {
    if constexpr (std::is_signed_v<weight_t>) {
      if (delta < static_cast<weight_t>(0)) { throw std::invalid_argument("SSSP delta must not be negative"); }
    }
    _delta = delta;
  }

  /// @brief Returns the bucket width of delta-stepping, or 0 when run() executes Bellman-Ford.
  weight_t getDelta() const { return _delta; }

  /**
   * @brief Initializes the Single Source Shortest Path (SSSP) algorithm instance.
   *
   * This function initializes the SSSP algorithm by creating a new instance of
   * the SSSPInstance class with the provided graph and source vertex. It also
   * sets the distance to the source vertex to zero.
   *
   * @param source The source vertex from which to start the SSSP algorithm.
   */
  void init(vertex_t source) { _instance = std::make_unique<detail::SSSPInstance<GraphType>>(_g, source); }


  /**
   * @brief Resets the internal state of the instance.
   *
   * This function calls the reset method on the internal instance,
   * effectively resetting its state to the initial configuration.
   */
  void reset() { _instance.reset(); }

  /**
   * @brief Executes the Single Source Shortest Path (SSSP) algorithm.
   *
   * This function runs the SSSP algorithm on a graph instance. It initializes the necessary
   * data structures and iteratively processes the graph to compute the shortest paths from
   * the source vertex to all other vertices.
   *
   * @throws std::runtime_error if the SSSP instance is not initialized.
   *
   * The function performs the following steps:
   * 1. Initializes the in_frontier with the source vertex.
   * 2. Iteratively processes the graph until the in_frontier is empty:
   *    a. Advances the frontier, relaxing the out-edges with an atomic minimum; vertices whose distance improved
   *       enter the out_frontier.
   *    b. Filters the out_frontier into the in_frontier, keeping each vertex once per iteration.
   *    c. Clears the out_frontier and increments the iteration counter.
   *
   * Profiling events are recorded if ENABLE_PROFILING is defined.
   *
   * @tparam EnableProfiling Unused; profiling is controlled by the `ENABLE_PROFILING` macro.
   */
  template<bool EnableProfiling = false>
  void run() {
    if (!_instance) { throw std::runtime_error("SSSP instance not initialized"); }
    if (_delta > static_cast<weight_t>(0)) {
      if (useSparseFrontier()) {
        runDeltaStepping<sygraph::frontier::frontier_type::sparse>();
      } else {
        runDeltaStepping<sygraph::frontier::frontier_type::mlb>();
      }
      return;
    }
    if (useSparseFrontier()) {
      runSparse();
      return;
    }

    auto& G = _instance->G;
    auto& source = _instance->source;
    auto& distances = _instance->distances;
    auto& parents = _instance->parents;
    auto& visited = _instance->visited;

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
    if constexpr (sygraph::profiling_enabled) { sygraph::Profiler::addVisitedEdges(_instance->getVisitedEdges()); }
  }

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

private:
  /// Sparse frontiers pay off on graphs with a low average degree (road networks): many iterations, few vertices each.
  bool useSparseFrontier() const {
    const auto& G = _instance->G;
    const double average_degree = static_cast<double>(G.getEdgeCount()) / static_cast<double>(std::max<size_t>(1, G.getVertexCount()));
    return average_degree < sygraph::operators::automatic_degree_threshold;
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
    auto& G = _instance->G;
    auto distances = _instance->distances;
    sycl::queue& queue = G.getQueue();
    // Waiting for each command is only needed when the queue does not order them.
    const bool wait_each = !queue.is_in_order();

    auto in_frontier = sygraph::frontier::makeFrontier<frontier_view::vertex, frontier_type::sparse>(queue, G);
    auto out_frontier = sygraph::frontier::makeFrontier<frontier_view::vertex, frontier_type::sparse>(queue, G);
    in_frontier.insert(_instance->source);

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

    if constexpr (sygraph::profiling_enabled) { sygraph::Profiler::addVisitedEdges(_instance->getVisitedEdges()); }
  }

  /// Returns `a + delta`, or unreachable() if the sum would not fit.
  static weight_t addDelta(weight_t a, weight_t delta) { return a >= unreachable() - delta ? unreachable() : a + delta; }

  /**
   * Delta-stepping, near-far variant. The near frontier holds the vertices to relax whose distance is below
   * `threshold`; the advance sends the vertices it improves to the near output if their distance is below the
   * threshold and to the far pile (a sparse frontier) otherwise. When the near frontier is empty, the next bucket starts
   * at the smallest distance in the far pile that is not below the old threshold, and filter::split() moves the
   * vertices below the new threshold into the near frontier.
   *
   * A far vertex whose distance later dropped below the threshold was relaxed from the near frontier already; it stays
   * in the far pile, is moved to the near frontier by the next split and relaxes its edges once more without effect.
   *
   * @tparam NearType The type of the near frontiers: `sparse` on low-degree graphs, `mlb` otherwise.
   */
  template<sygraph::frontier::frontier_type NearType>
  void runDeltaStepping() {
    using sygraph::frontier::frontier_type;
    using sygraph::frontier::frontier_view;
    namespace ops = sygraph::operators;
    auto& G = _instance->G;
    auto distances = _instance->distances;
    const weight_t delta = _delta;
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
    near.insert(_instance->source);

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
      weight_t next = unreachable();
      ops::compute::reduce<frontier_view::vertex, sycl::minimum<weight_t>>(G, far, next, [=](auto v, auto& acc) {
        const weight_t d = distances[v];
        if (d >= settled) { acc.combine(d); }
      }).waitAndThrow();
      // Only stale entries are left: every vertex is settled.
      if (next == unreachable()) { break; }
      threshold = addDelta(next, delta);

      const weight_t limit = threshold;
      auto e = ops::filter::split(G, far, near, far_next, [=](auto v) { return distances[v] < limit; });
      sygraph::Counters::label("split", iter);
      if (wait_each) { e.waitAndThrow(); }
      sygraph::Profiler::addEvent(e, "split");
      sygraph::frontier::swap(far, far_next);
    }

    if constexpr (sygraph::profiling_enabled) { sygraph::Profiler::addVisitedEdges(_instance->getVisitedEdges()); }
  }

  GraphType& _g;
  std::unique_ptr<detail::SSSPInstance<GraphType>> _instance;
  weight_t _delta = 0;
};

} // namespace algorithms
} // namespace sygraph
