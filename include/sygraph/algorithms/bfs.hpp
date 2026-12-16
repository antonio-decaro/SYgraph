/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <optional>

#include "sygraph/operators/config.hpp"
#include <sycl/sycl.hpp>

#include <cstdint>
#include <memory>
#include <set>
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
   * @param alpha Hybrid only: switch from push to pull when the frontier's out-edges exceed `unexplored / alpha`, where
   *              `unexplored` counts the in-edges of the unvisited vertices (what a pull step reads), and the frontier's
   *              out-edges grew since the previous level.
   * @param beta Hybrid only: switch from pull back to push when the frontier holds fewer than `n / beta` vertices and
   *             shrank since the previous level.
   * @return The number of levels, and which levels ran as push or pull.
   * @throws std::runtime_error if the BFS instance is not initialized.
   */
  BFSRunDetails run(bfs_direction direction = bfs_direction::push, float alpha = 1.0f, float beta = 1.0f) {
    BFSRunDetails details;
    if (!_instance) { throw std::runtime_error("BFS instance not initialized"); }
    if (direction == bfs_direction::push && useSparseFrontier()) { return runSparsePush(); }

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

    // Pull steps read the visited vertices (every level so far) as their input frontier instead of the current level:
    // the advance then scans only the unvisited vertices, and its candidate list (the words of `visited` that are not
    // full yet) shrinks as the search advances. The sources it accepts are unchanged: in a level-synchronous BFS, a
    // visited in-neighbour of an unvisited vertex is necessarily on the current level (one on an earlier level would
    // already have reached it). The pull functor's `distances[dst] == iter` check rejects the vertices reached earlier
    // in the same step. Push-only searches never pull, so they do not track it.
    const bool track_visited = direction != bfs_direction::push;
    std::optional<decltype(in_frontier)> visited;
    if (track_visited) {
      visited.emplace(sygraph::frontier::makeFrontier<frontier_view_t::vertex, frontier_impl_t::mlb>(queue, G));
      visited->insert(source);
    }
    auto visited_dev = track_visited ? visited->getDeviceFrontier() : in_frontier.getDeviceFrontier();

    size_t size = G.getVertexCount();
    auto g_device = G.getDeviceGraph();
    int iter = 0;

    sygraph::Event e;

    auto push_step = [&](sygraph::frontier::size::frontier_size_t expected_size) {
      return sygraph::operators::advance::frontier<load_balance_t::workgroup_mapped, frontier_view_t::vertex, frontier_view_t::vertex>(
          G,
          in_frontier,
          out_frontier,
          [=](auto src, auto dst, auto edge, auto weight) -> bool {
            if (distances[dst] == size + 1) {
              distances[dst] = iter + 1;
              // Several sources may race here; any of them is a valid parent (all are at distance iter).
              parents[dst] = src;
              if (track_visited) { visited_dev.insert(dst); }
              return true;
            }
            return false;
          },
          expected_size);
    };

    auto pull_step = [&]() {
      return sygraph::operators::advance::
          frontier<direction_t::pull, load_balance_t::workgroup_mapped, frontier_view_t::vertex, frontier_view_t::vertex>(
              G,
              *visited,
              out_frontier,
              [=](auto src, auto dst, auto edge, auto weight) -> bool {
                if (distances[src] == size + 1 && distances[dst] == iter) {
                  distances[src] = iter + 1;
                  parents[src] = dst;
                  visited_dev.insert(src);
                  return true;
                }
                return false;
              },
              sygraph::frontier::size::fetch_from_memory);
    };

    bool push = direction != bfs_direction::pull;
    const bool hybrid = direction == bfs_direction::hybrid;

    // Hybrid state. `unexplored` is kept as a running total instead of being recomputed over the whole graph at every
    // level: it starts as every in-edge and loses the in-edges of each level's newly visited vertices.
    size_t unexplored = 0;
    size_t prev_out_edges = 0;    // the previous frontier's out-edges, to tell whether the frontier is growing
    size_t prev_frontier_size = 0; // the previous frontier's size, while pulling
    if (hybrid) { unexplored = G.getEdgeCount() - fetchFrontierDegrees(in_frontier).in; }

    // Set when the hybrid heuristic built the active list of the next input frontier (its degree reduction reads it),
    // so the next push advance can skip rebuilding the same list.
    bool list_current = false;

    while (!in_frontier.empty()) {
      if (push) {
        e = push_step(list_current ? sygraph::frontier::size::reuse_active_list : sygraph::frontier::size::fetch_from_memory);
        details.push_steps.insert(iter);
      } else {
        e = pull_step();
        details.pull_steps.insert(iter);
      }
      sygraph::Counters::label(push ? "push" : "pull", iter);
      e.waitAndThrow();
      sygraph::Profiler::addEvent(e, "advance");
      if (hybrid) {
        const auto degrees = fetchFrontierDegrees(out_frontier);
        unexplored -= degrees.in;
        if (push) {
          if (degrees.out > unexplored / alpha && degrees.out > prev_out_edges) {
            push = false;
            prev_frontier_size = out_frontier.size();
          }
        } else {
          const size_t frontier_size = out_frontier.size();
          if (frontier_size < prev_frontier_size && frontier_size < G.getVertexCount() / beta) { push = true; }
          prev_frontier_size = frontier_size;
        }
        prev_out_edges = degrees.out;
      }
      // The degree reduction built the next input frontier's active list.
      list_current = hybrid && push;
      sygraph::frontier::swap(in_frontier, out_frontier);
      out_frontier.clear();
      iter++;
    }

    if constexpr (sygraph::profiling_enabled) { sygraph::Profiler::addVisitedEdges(_instance->getVisitedEdges()); }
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

  /**
   * Whether a push search should use sparse frontiers: on low-degree graphs (road networks, meshes), whose thousands of
   * small levels are dominated by per-level costs that grow with the graph in the MLB frontier.
   */
  bool useSparseFrontier() const {
    const auto& G = _instance->G;
    const double average_degree = static_cast<double>(G.getEdgeCount()) / static_cast<double>(std::max<size_t>(1, G.getVertexCount()));
    return average_degree < sygraph::operators::automatic_degree_threshold;
  }

  /**
   * Push search over sparse frontiers: each level costs time proportional to the frontier. The advance reads the
   * frontier's size on the device; on an in-order queue the only host synchronisation per level is the loop condition.
   */
  BFSRunDetails runSparsePush() {
    using sygraph::frontier::frontier_type;
    using sygraph::frontier::frontier_view;
    auto& G = _instance->G;
    auto distances = _instance->distances;
    auto parents = _instance->parents;
    const size_t size = G.getVertexCount();
    sycl::queue& queue = G.getQueue();
    // Waiting for each command is only needed when the queue does not order them.
    const bool wait_each = !queue.is_in_order();

    auto in_frontier = sygraph::frontier::makeFrontier<frontier_view::vertex, frontier_type::sparse>(queue, G);
    auto out_frontier = sygraph::frontier::makeFrontier<frontier_view::vertex, frontier_type::sparse>(queue, G);
    in_frontier.insert(_instance->source);

    BFSRunDetails details;
    int iter = 0;
    while (!in_frontier.empty()) {
      auto e = sygraph::operators::advance::frontier<sygraph::operators::load_balancer::automatic, frontier_view::vertex, frontier_view::vertex>(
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
          sygraph::frontier::size::infer_from_device);
      sygraph::Counters::label("push", iter);
      if (wait_each) { e.waitAndThrow(); }
      sygraph::Profiler::addEvent(e, "advance");
      details.push_steps.insert(iter);
      sygraph::frontier::swap(in_frontier, out_frontier);
      auto clear_e = out_frontier.clearAsync();
      if (wait_each) { clear_e.waitAndThrow(); }
      iter++;
    }

    if constexpr (sygraph::profiling_enabled) { sygraph::Profiler::addVisitedEdges(_instance->getVisitedEdges()); }
    details.iterations = iter;
    return details;
  }

  /// Out- and in-degree sums over a frontier's vertices.
  struct FrontierDegrees {
    size_t out = 0; ///< Edges a push step from this frontier reads.
    size_t in = 0;  ///< In-edges of these vertices: what pull steps no longer read once they are visited.
  };

  /**
   * @brief Sums the out- and in-degrees of a frontier's vertices.
   *
   * Both sums are at most the edge count, so when it fits in 32 bits one reduction computes both, packed in the two
   * halves of a 64-bit accumulator; larger graphs use one reduction per sum.
   */
  template<typename F>
  FrontierDegrees fetchFrontierDegrees(const F& frontier) {
    auto& G = _instance->G;
    auto out_graph = G.getDeviceGraph();
    auto in_graph = G.getInverseDeviceGraph();
    using frontier_view_t = sygraph::frontier::frontier_view;
    FrontierDegrees degrees;

    auto reduce = [&](uint64_t& acc, auto&& functor) {
      auto e = sygraph::operators::compute::reduce<frontier_view_t::vertex, sycl::plus<uint64_t>>(G, frontier, acc, functor);
      e.waitAndThrow();
      sygraph::Profiler::addEvent(e, "computeFrontierDegree");
    };

    if (G.getEdgeCount() < (uint64_t{1} << 32)) {
      uint64_t packed = 0;
      reduce(packed, [=](auto v, auto& acc) { acc += (static_cast<uint64_t>(out_graph.getDegree(v)) << 32) | static_cast<uint64_t>(in_graph.getDegree(v)); });
      degrees.out = static_cast<size_t>(packed >> 32);
      degrees.in = static_cast<size_t>(packed & 0xFFFFFFFFu);
    } else {
      uint64_t out = 0;
      uint64_t in = 0;
      reduce(out, [=](auto v, auto& acc) { acc += static_cast<uint64_t>(out_graph.getDegree(v)); });
      reduce(in, [=](auto v, auto& acc) { acc += static_cast<uint64_t>(in_graph.getDegree(v)); });
      degrees.out = static_cast<size_t>(out);
      degrees.in = static_cast<size_t>(in);
    }
    return degrees;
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
   * A push search on a hypergraph whose vertex degrees and hyperedge cardinalities are both low on average runs over
   * sparse frontiers, as BFS does on low-degree graphs: each level then costs time proportional to its frontier.
   *
   * @param direction Push, pull or hybrid (see bfs_direction).
   * @param alpha Hybrid only: a hop pulls when its frontier holds more than `side / alpha` elements.
   */
  size_t run(bfs_direction direction = bfs_direction::push, float alpha = 20.0f) {
    if (_vlevel == nullptr) { throw std::runtime_error("HypergraphBFS instance not initialized"); }
    _pull_hops = 0;
    if (direction == bfs_direction::push && useSparseFrontier()) { return runSparsePush(); }

    auto& q = _h.getQueue();
    using fv = frontier::frontier_view;
    using ft = frontier::frontier_type;
    using lb = operators::load_balancer;
    using dir = operators::direction;

    auto vin = frontier::makeFrontier<fv::vertex, ft::mlb>(q, _h.vertices());
    auto vout = frontier::makeFrontier<fv::vertex, ft::mlb>(q, _h.vertices());
    auto ef = frontier::makeFrontier<fv::vertex, ft::mlb>(q, _h.hyperedges());
    vin.insert(_source);

    // Pull hops need the unvisited elements of each side as candidates. A claim removes its element, whatever the
    // direction of the hop. Push-only searches never pull, so they do not track them.
    const bool track = direction != bfs_direction::push;
    std::optional<decltype(vin)> vcand;
    std::optional<decltype(ef)> ecand;
    if (track) {
      vcand.emplace(frontier::makeFrontier<fv::vertex, ft::mlb>(q, _h.vertices()));
      ecand.emplace(frontier::makeFrontier<fv::vertex, ft::mlb>(q, _h.hyperedges()));
      fillAll(*vcand, _h.getVertexCount());
      fillAll(*ecand, _h.getHyperedgeCount());
      vcand->remove(_source);
    }
    auto vcand_dev = track ? vcand->getDeviceFrontier() : vout.getDeviceFrontier();
    auto ecand_dev = track ? ecand->getDeviceFrontier() : ef.getDeviceFrontier();

    auto pulls = [&](const auto& f, size_t side) {
      if (direction == bfs_direction::hybrid) { return static_cast<float>(f.size()) > static_cast<float>(side) / alpha; }
      return direction == bfs_direction::pull;
    };

    level_t* vlevel = _vlevel;
    level_t* elevel = _elevel;
    level_t level = 0;
    while (!vin.empty()) {
      // Vertices -> hyperedges: the hyperedges reached get this level.
      sygraph::Event e;
      if (pulls(vin, _h.getVertexCount())) {
        e = operators::advance::frontier<dir::pull, lb::workgroup_mapped, fv::vertex, fv::vertex>(
            _h.vertices(), vin, *ecand, ef, [=](auto he, auto, auto, auto) -> bool {
              return claimAndRemove(elevel + he, level, ecand_dev, he, true);
            });
        sygraph::Counters::label("pull_to_hyperedges", level);
        ++_pull_hops;
      } else {
        e = operators::advance::frontier<lb::workgroup_mapped, fv::vertex, fv::vertex>(
            _h.vertices(), vin, ef, [=](auto, auto he, auto, auto) -> bool { return claimAndRemove(elevel + he, level, ecand_dev, he, track); });
        sygraph::Counters::label("push_to_hyperedges", level);
      }
      e.waitAndThrow();
      sygraph::Profiler::addEvent(e, "advance_to_hyperedges");

      // Hyperedges -> vertices: the vertices reached get the next level.
      if (pulls(ef, _h.getHyperedgeCount())) {
        e = operators::advance::frontier<dir::pull, lb::workgroup_mapped, fv::vertex, fv::vertex>(
            _h.hyperedges(), ef, *vcand, vout, [=](auto v, auto, auto, auto) -> bool {
              return claimAndRemove(vlevel + v, level + 1, vcand_dev, v, true);
            });
        sygraph::Counters::label("pull_to_vertices", level);
        ++_pull_hops;
      } else {
        e = operators::advance::frontier<lb::workgroup_mapped, fv::vertex, fv::vertex>(
            _h.hyperedges(), ef, vout, [=](auto, auto v, auto, auto) -> bool { return claimAndRemove(vlevel + v, level + 1, vcand_dev, v, track); });
        sygraph::Counters::label("push_to_vertices", level);
      }
      e.waitAndThrow();
      sygraph::Profiler::addEvent(e, "advance_to_vertices");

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
  /**
   * Whether a push search should use sparse frontiers: when both the average vertex degree and the average hyperedge
   * cardinality are below the threshold of the automatic load balancer, as BFS does on graphs. Such hypergraphs have many
   * small levels, whose per-level costs grow with the hypergraph in the MLB frontier.
   */
  bool useSparseFrontier() const {
    const auto pins = static_cast<double>(_h.getPinCount());
    const double vertex_degree = pins / static_cast<double>(std::max<size_t>(1, _h.getVertexCount()));
    const double hyperedge_cardinality = pins / static_cast<double>(std::max<size_t>(1, _h.getHyperedgeCount()));
    return std::max(vertex_degree, hyperedge_cardinality) < sygraph::operators::automatic_degree_threshold;
  }

  /**
   * Push search over sparse frontiers. Both hops use the automatic load balancer, which picks the sub-group mapping on
   * the low-degree side views. On an in-order queue the only host synchronisation per level is the loop condition.
   */
  size_t runSparsePush() {
    using fv = frontier::frontier_view;
    using ft = frontier::frontier_type;
    using lb = operators::load_balancer;
    auto& q = _h.getQueue();
    // Waiting for each command is only needed when the queue does not order them.
    const bool wait_each = !q.is_in_order();

    auto vin = frontier::makeFrontier<fv::vertex, ft::sparse>(q, _h.vertices());
    auto vout = frontier::makeFrontier<fv::vertex, ft::sparse>(q, _h.vertices());
    auto ef = frontier::makeFrontier<fv::vertex, ft::sparse>(q, _h.hyperedges());
    vin.insert(_source);

    level_t* vlevel = _vlevel;
    level_t* elevel = _elevel;
    level_t level = 0;
    while (!vin.empty()) {
      auto e = operators::advance::frontier<lb::automatic, fv::vertex, fv::vertex>(
          _h.vertices(), vin, ef, [=](auto, auto he, auto, auto) -> bool { return claim(elevel + he, level); }, frontier::size::infer_from_device);
      sygraph::Counters::label("push_to_hyperedges", level);
      if (wait_each) { e.waitAndThrow(); }
      sygraph::Profiler::addEvent(e, "advance_to_hyperedges");

      e = operators::advance::frontier<lb::automatic, fv::vertex, fv::vertex>(
          _h.hyperedges(),
          ef,
          vout,
          [=](auto, auto v, auto, auto) -> bool { return claim(vlevel + v, level + 1); },
          frontier::size::infer_from_device);
      sygraph::Counters::label("push_to_vertices", level);
      if (wait_each) { e.waitAndThrow(); }
      sygraph::Profiler::addEvent(e, "advance_to_vertices");

      frontier::swap(vin, vout);
      auto clear_e = vout.clearAsync();
      if (wait_each) { clear_e.waitAndThrow(); }
      clear_e = ef.clearAsync();
      if (wait_each) { clear_e.waitAndThrow(); }
      ++level;
    }
    return level;
  }

  // Sets *slot to value if it is still unreached; true for exactly one caller.
  static SYCL_EXTERNAL bool claim(level_t* slot, level_t value) {
    sycl::atomic_ref<level_t, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(*slot);
    level_t expected = unreached();
    return ref.compare_exchange_strong(expected, value);
  }

  // As claim(), and with `track` also removes `id` from the candidates of later pull hops.
  template<typename CandidatesT>
  static SYCL_EXTERNAL bool claimAndRemove(level_t* slot, level_t value, const CandidatesT& candidates, vertex_t id, bool track) {
    if (!claim(slot, value)) { return false; }
    if (track) { candidates.remove(id); }
    return true;
  }

  template<typename FrontierT>
  void fillAll(FrontierT& f, size_t n) {
    if (n == 0) { return; }
    auto dev = f.getDeviceFrontier();
    _h.getQueue().parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { dev.insert(static_cast<vertex_t>(i[0])); }).wait();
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
