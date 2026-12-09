/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "sygraph/operators/config.hpp"
#include <sycl/sycl.hpp>

#include <sygraph/frontier/frontier.hpp>
#include <sygraph/graph/graph.hpp>
#include <sygraph/operators/advance/advance.hpp>
#include <sygraph/operators/for/for.hpp>
#include <sygraph/sync/atomics.hpp>
#include <sygraph/utils/memory.hpp>
#ifdef ENABLE_PROFILING
#include <sygraph/utils/profiler.hpp>
#endif
#include <cstdint>
#include <memory>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

/**
 * @namespace sygraph
 * @brief Namespace for the SYgraph library.
 *
 * The sygraph namespace contains classes and functions for graph algorithms and data structures.
 */
namespace sygraph {
/**
 * @brief Ready-to-use graph algorithms built on the operators.
 *
 * Every algorithm is used as: construct with the graph, `init(...)`, `run(...)`, then read the results with the getters.
 */
namespace algorithms {

/**
 * @brief Traversal strategy of BFS::run().
 */
enum class bfs_direction {
  push,   /**< Every level expands the out-edges of the frontier. */
  pull,   /**< Every level lets each unvisited vertex search its in-neighbours for a parent. */
  hybrid, /**< Direction-optimising: switches between push and pull with the `alpha` and `beta` heuristics. */
};

/**
 * @brief Statistics of a BFS::run().
 */
struct BFSRunDetails {
  size_t iterations = 0;       ///< Number of levels processed.
  std::set<size_t> push_steps; ///< Levels processed with a push advance.
  std::set<size_t> pull_steps; ///< Levels processed with a pull advance.
};

namespace detail {
/**
 * @brief Represents an instance of the Breadth-First Search (BFS) algorithm on a graph.
 *
 * The BFSInstance struct encapsulates the necessary data and operations for performing the BFS algorithm on a graph.
 * It stores the graph, the source vertex, and arrays for distances and parents.
 */
template<typename GraphType>
struct BFSInstance {
  using vertex_t = typename GraphType::vertex_t;
  using edge_t = typename GraphType::edge_t;

  GraphType& G;      /**< The graph on which the BFS algorithm will be performed. */
  vertex_t source;   /**< The source vertex for the BFS algorithm. */
  edge_t* distances; /**< Array to store the distances from the source vertex to each vertex in the graph. */
  vertex_t* parents; /**< Array to store the parent vertex of each vertex in the graph during the BFS traversal. */

  /**
   * @brief Constructs a BFSInstance object.
   *
   * @param G The graph on which the BFS algorithm will be performed.
   * @param source The source vertex for the BFS algorithm.
   */
  BFSInstance(GraphType& G, vertex_t source) : G(G), source(source) {
    sycl::queue& queue = G.getQueue();
    size_t size = G.getVertexCount();

    // Initialize distances
    distances = memory::detail::memoryAlloc<edge_t, memory::space::device>(size, queue);
    parents = memory::detail::memoryAlloc<vertex_t, memory::space::device>(size, queue);
    queue.fill(distances, static_cast<edge_t>(size + 1), size).wait_and_throw();
    queue.fill(&distances[source], static_cast<edge_t>(0), 1);
    // Initialize parents
    queue.fill(parents, static_cast<vertex_t>(-1), size);
    queue.wait_and_throw();

  }

  size_t getVisitedVertices() const {
    size_t vertex_count = G.getVertexCount();
    size_t visited_nodes = 0;
    auto& queue = G.getQueue();
    std::vector<edge_t> dists (vertex_count);
    queue.copy(distances, dists.data(), vertex_count).wait();

    for (size_t i = 0; i < G.getVertexCount(); i++) {
      if (dists[i] != static_cast<edge_t>(vertex_count + 1)) { visited_nodes++; }
    }
    return visited_nodes;
  }

  size_t getVisitedEdges() const {
    size_t vertex_count = G.getVertexCount();
    size_t visited_edges = 0;
    auto& queue = G.getQueue();
    std::vector<edge_t> dists (vertex_count); 
    queue.copy(distances, dists.data(), vertex_count).wait();
    
    for (size_t i = 0; i < G.getVertexCount(); i++) {
      if (dists[i] != static_cast<edge_t>(vertex_count + 1)) { visited_edges += G.getDegree(i); }
    }
    return visited_edges;
  }

  /**
   * @brief Destroys the BFSInstance object and frees the allocated memory.
   */
  ~BFSInstance() {
    memory::detail::releaseUSM(distances, G.getQueue());
    memory::detail::releaseUSM(parents, G.getQueue());
  }
};
} // namespace detail

/**
 * @brief Represents the Breadth-First Search (BFS) algorithm.
 *
 * The BFS algorithm is used to traverse or search a graph in a breadthward motion,
 * starting from a given source vertex. It visits all the vertices at the same level
 * before moving to the next level.
 *
 * @tparam GraphType The type of the graph on which the BFS algorithm will be performed.
 */
template<typename GraphType>
class BFS {
  using vertex_t = typename GraphType::vertex_t;
  using edge_t = typename GraphType::edge_t;

public:
  /**
   * @brief Constructs a BFS object.
   * @param g The graph to search. It must outlive this object.
   */
  BFS(GraphType& g) : _g(g) {};

  /**
   * @brief Allocates and initializes the device state for a search from `source`.
   *
   * Call it again to start a new search.
   *
   * @param source The source vertex for the BFS algorithm.
   */
  void init(vertex_t source) { _instance = std::make_unique<detail::BFSInstance<GraphType>>(_g, source); }

  /**
   * @brief Frees the device state.
   */
  void reset() { _instance.reset(); }

  /**
   * @brief Runs the BFS algorithm.
   *
   * Blocks until the search completes.
   *
   * @param direction The direction of the BFS traversal (push, pull, or hybrid).
   * @param alpha Hybrid only: switch from push to pull when the out-degree of the frontier exceeds
   *              `unexplored_edges / alpha`.
   * @param beta Hybrid only: switch from pull back to push when the frontier holds fewer than `n / beta` vertices.
   * @return The number of levels, and which levels ran as push or pull.
   * @throws std::runtime_error if the BFS instance is not initialized.
   */
  BFSRunDetails run(bfs_direction direction = bfs_direction::push, float alpha = 1.0f, float beta = 1.0f) {
    BFSRunDetails details;
    if (!_instance) { throw std::runtime_error("BFS instance not initialized"); }

    auto& G = _instance->G;
    auto& source = _instance->source;
    auto& distances = _instance->distances;
    auto& parents = _instance->parents;

    sycl::queue& queue = G.getQueue();

    using load_balance_t = sygraph::operators::load_balancer;
    using direction_t = sygraph::operators::direction;
    using frontier_view_t = sygraph::frontier::frontier_view;
    using frontier_impl_t = sygraph::frontier::frontier_type;

    auto in_frontier = sygraph::frontier::makeFrontier<frontier_view_t::vertex, frontier_impl_t::mlb>(queue, G);
    auto out_frontier = sygraph::frontier::makeFrontier<frontier_view_t::vertex, frontier_impl_t::mlb>(queue, G);

    in_frontier.insert(source);

    size_t size = G.getVertexCount();
    auto g_device = G.getDeviceGraph();
    int iter = 0;

    sygraph::Event e;

    auto push_step = [&]() {
      return sygraph::operators::advance::frontier<load_balance_t::workgroup_mapped, frontier_view_t::vertex, frontier_view_t::vertex>(
          G,
          in_frontier,
          out_frontier,
          [=](auto src, auto dst, auto edge, auto weight) -> bool {
            if (distances[dst] == size + 1) {
              distances[dst] = iter + 1;
              // Several sources may race here; any of them is a valid parent (all are at distance iter).
              parents[dst] = src;
              return true;
            }
            return false;
          },
          sygraph::frontier::size::fetch_from_memory);
    };

    auto pull_step = [&]() {
      return sygraph::operators::advance::
          frontier<direction_t::pull, load_balance_t::workgroup_mapped, frontier_view_t::vertex, frontier_view_t::vertex>(
              G,
              in_frontier,
              out_frontier,
              [=](auto src, auto dst, auto edge, auto weight) -> bool {
                if (distances[src] == size + 1 && distances[dst] == iter) {
                  distances[src] = iter + 1;
                  parents[src] = dst;
                  return true;
                }
                return false;
              },
              sygraph::frontier::size::fetch_from_memory);
    };

    bool push = direction != bfs_direction::pull;
    size_t n_push_step = 0;
    size_t n_pull_step = 0;

    while (!in_frontier.empty()) {
      if (push) {
        e = push_step();
        details.push_steps.insert(iter);
      } else {
        e = pull_step();
        details.pull_steps.insert(iter);
      }
      e.waitAndThrow();
#ifdef ENABLE_PROFILING
      sygraph::Profiler::addEvent(e, "advance");
#endif
      evaluateHeuristic(alpha, beta, out_frontier, direction, push);
      sygraph::frontier::swap(in_frontier, out_frontier);
      out_frontier.clear();
      iter++;
    }

#ifdef ENABLE_PROFILING
    sygraph::Profiler::addVisitedEdges(_instance->getVisitedEdges());
#endif
    details.iterations = iter;
    return details;
  }

  /**
   * @brief Returns the hop distance from the source to a vertex.
   *
   * @param vertex The vertex for which to get the distance.
   * @return The number of hops, or `getVertexCount() + 1` if the vertex was not reached.
   */
  edge_t getDistance(size_t vertex) const {
    edge_t distance;
    _instance->G.getQueue().copy(_instance->distances + vertex, &distance, 1).wait();
    return distance;
  }

  /**
   * @brief Returns the hop distances from the source to all vertices.
   *
   * @return A vector of distances; unreached vertices hold `getVertexCount() + 1`.
   */
  std::vector<edge_t> getDistances() const {
    std::vector<edge_t> distances(_instance->G.getVertexCount());
    sycl::queue& queue = _instance->G.getQueue();
    queue.copy(_instance->distances, distances.data(), distances.size()).wait();
    return distances;
  }

  /**
   * @brief Returns the parent of a vertex in the BFS tree.
   *
   * @param vertex The vertex for which to get the parent.
   * @return A neighbour one level closer to the source, or `vertex_t(-1)` for the source and unreached vertices.
   */
  vertex_t getParent(size_t vertex) const {
    vertex_t parent;
    _instance->G.getQueue().copy(_instance->parents + vertex, &parent, 1).wait();
    return parent;
  }

  /**
   * @brief Returns the parent vertices for all vertices in the graph.
   *
   * The parent of a reached vertex is a neighbour one level closer to the source. The source and the unreached
   * vertices have parent `vertex_t(-1)`.
   *
   * @return A vector of parent vertices.
   */
  std::vector<vertex_t> getParents() const {
    std::vector<vertex_t> parents(_instance->G.getVertexCount());
    sycl::queue& queue = _instance->G.getQueue();
    queue.copy(_instance->parents, parents.data(), parents.size()).wait();
    return parents;
  }

private:
  GraphType& _g;
  std::unique_ptr<detail::BFSInstance<GraphType>> _instance;

  template<typename F>
  size_t fetchFrontierDegree(const F& frontier) {
    size_t total_degree = 0;
    auto& G = _instance->G;
    auto g_device = G.getDeviceGraph();

    auto e = sygraph::operators::compute::reduce<sygraph::frontier::frontier_view::vertex, sycl::plus<size_t>>(
        G, frontier, total_degree, [=](auto v, auto& accumulator) { accumulator += g_device.getDegree(v); });
    e.waitAndThrow();
#ifdef ENABLE_PROFILING
    sygraph::Profiler::addEvent(e, "computeFrontierDegree");
#endif
    return total_degree;
  }

  uint32_t fetchUnexploredDegree() {
    auto& G = _instance->G;
    sycl::queue& queue = G.getQueue();
    auto g_device = G.getDeviceGraph();

    sycl::buffer<uint32_t, 1> degree_buf(sycl::range<1>(1));

    auto distances = _instance->distances;
    size_t nodes = G.getVertexCount();

    auto e = queue.submit([&](sycl::handler& cgh) {
      auto sum_reduction = sycl::reduction<uint32_t>(degree_buf, cgh, sycl::plus<uint32_t>(), sycl::property::reduction::initialize_to_identity{});

      cgh.parallel_for(sycl::range<1>(nodes), sum_reduction, [=](sycl::id<1> idx, auto& sum) {
        size_t vertex = idx[0];
        if (distances[vertex] == nodes + 1) { sum += static_cast<uint32_t>(g_device.getDegree(vertex)); }
      });
    });
    e.wait();
#ifdef ENABLE_PROFILING
    sygraph::Profiler::addEvent(e, "computeUnexploredDegree");
#endif
    auto degree_host = degree_buf.get_host_access();
    return degree_host[0];
  }

  template<typename F>
  bool shouldSwitchToPull(const F& frontier, float alpha) {
    uint32_t frontier_degree = fetchFrontierDegree(frontier);
    uint32_t unexplored_degree = fetchUnexploredDegree();

    return frontier_degree > (unexplored_degree / alpha);
  }

  template<typename F>
  bool shouldSwitchToPush(const F& frontier, float beta) {
    auto& G = _instance->G;
    auto frontier_size = frontier.size();
    auto total_nodes = G.getVertexCount();
    return frontier_size < (total_nodes / beta);
  }

  template<typename F>
  void evaluateHeuristic(const float alpha, const float beta, const F& frontier, bfs_direction direction, bool& push) {
    if (direction == bfs_direction::hybrid) {
      if (push) {
        if (shouldSwitchToPull(frontier, alpha)) { push = false; }
      } else {
        if (shouldSwitchToPush(frontier, beta)) { push = true; }
      }
    }
  }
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
 * sygraph::algorithms::HypergraphBFS bfs{H};
 * bfs.init(source);
 * bfs.run();
 * auto levels = bfs.getVertexLevels();
 * @endcode
 */
template<typename HypergraphT>
class HypergraphBFS {
  using vertex_t = typename HypergraphT::vertex_t;
  using level_t = uint32_t;

public:
  explicit HypergraphBFS(HypergraphT& H) : _h(H) {}

  ~HypergraphBFS() { release(); }

  HypergraphBFS(const HypergraphBFS&) = delete;
  HypergraphBFS& operator=(const HypergraphBFS&) = delete;

  /// @brief The level of vertices and hyperedges that the search did not reach.
  static constexpr level_t unreached() { return UINT32_MAX; }

  /// @brief Allocates the level arrays and sets the source.
  void init(vertex_t source) {
    if (source >= _h.getVertexCount()) { throw std::out_of_range("HypergraphBFS source out of range"); }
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
    if (_vlevel == nullptr) { throw std::runtime_error("HypergraphBFS instance not initialized"); }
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
        operators::advance::expand(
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
    if (src == nullptr) { throw std::runtime_error("HypergraphBFS instance not initialized"); }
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
} // namespace sygraph
