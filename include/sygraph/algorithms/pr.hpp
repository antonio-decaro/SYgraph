/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 *
 * Direction-optimizing PageRank (push / pull / hybrid / probe) on GPU (SYCL).
 *
 *   rank[v] = (1 - damping + dsum) / N
 *             + damping * sum_{(u,v) in E} rank[u] * weight(u,v) / Sigma_w(u)
 *
 * Convergence: L-infinity, stop when max_v |rank_new[v] - rank_old[v]| < epsilon.
 *
 * Edge weights are a runtime choice, init(weighted):
 *   - false (default): every edge counts 1 and weight(u,v) / Sigma_w(u) = 1 / outdeg(u).
 *   - true: contributions are multiplied by the edge weight and the out-degree is the
 *     sum of the weights. Weights must be non-negative; a vertex whose out-edges all
 *     weigh 0 is dangling, like one without out-edges.
 * Both edge kernels are compiled and the host picks one, so there is no per-edge
 * branch and the unweighted kernel never uses the edge weight, which lets the
 * compiler drop the values[] load.
 *
 * Library usage: everything edge-centric goes through the framework advance
 * operator (push: advance::vertices; pull: advance::frontier<pull_all> over the
 * inverse CSR). The remaining per-vertex kernels (OutDegree, ScaledRankInit,
 * InitialDangling, UpdateAndDangling) stay as raw queue.submit ON PURPOSE: the
 * library compute::execute/reduce operator (operators/for) only accepts an mlb
 * *vertex* frontier, so there is no whole-graph map/reduce to call, and
 * UpdateAndDangling needs TWO simultaneous sycl::reductions (maximum for delta +
 * plus for dsum), which compute::reduce cannot express.
 */
#pragma once

#include <sycl/sycl.hpp>

#include <sygraph/frontier/frontier.hpp>
#include <sygraph/graph/graph.hpp>
#include <sygraph/operators/advance/advance.hpp>
#include <sygraph/operators/config.hpp>
#include <sygraph/operators/for/for.hpp>
#include <sygraph/sync/atomics.hpp>
#include <sygraph/utils/counters.hpp>
#include <sygraph/utils/memory.hpp>

#include <sygraph/utils/profiler.hpp>

#include <chrono>
#include <cmath>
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
namespace algorithms {

/**
 * @brief Traversal strategy of PR::run().
 */
enum class pr_direction {
  push,   /**< Each vertex adds its contribution to its out-neighbours, with atomic additions. */
  pull,   /**< Each vertex sums the contributions of its in-neighbours (inverse CSR), without atomics. */
  hybrid, /**< Push on power-law graphs; otherwise push for the first `alpha * max_iter` iterations, then pull. */
  probe,  /**< Times one push and one pull iteration, then uses the faster one. */
};

/**
 * @brief Statistics of a PR::run().
 */
struct PRRunDetails {
  size_t iterations        = 0;     ///< Number of iterations run.
  std::set<size_t> push_steps;      ///< Iterations that used push.
  std::set<size_t> pull_steps;      ///< Iterations that used pull.
  bool  power_law_detected = false; ///< Whether the maximum out-degree exceeds sqrt(n).
  float max_out_deg        = 0.0f;  ///< The maximum out-degree.
};

namespace detail {

/**
 * @brief Factor applied to the contribution of an edge: its weight, or 1 if Weighted is false.
 */
template<bool Weighted, typename WeightT>
inline float prEdgeFactor(const WeightT& weight) {
  if constexpr (Weighted) {
    return static_cast<float>(weight);
  } else {
    return 1.0f;
  }
}

/**
 * @brief Push functor: the source adds its contribution to the destination.
 *
 * The edge functors are named types rather than lambdas, so the weighted and the unweighted
 * kernels get distinct device symbols in the same translation unit.
 */
template<bool Weighted>
struct PRPushFunctor {
  const float* scaled_rank;
  float* new_rank;

  template<typename VertexT, typename EdgeT, typename WeightT>
  bool operator()(const VertexT& src, const VertexT& dst, const EdgeT&, const WeightT& weight) const {
    sygraph::sync::atomicFetchAdd(new_rank + dst, scaled_rank[src] * prEdgeFactor<Weighted>(weight));
    return false;
  }
};

/**
 * @brief Pull functor, applied over the inverse CSR: src is the original destination (receives
 * rank) and dst the original source (contributes rank).
 */
template<bool Weighted>
struct PRPullFunctor {
  const float* scaled_rank;
  float* new_rank;

  template<typename VertexT, typename EdgeT, typename WeightT>
  bool operator()(const VertexT& src, const VertexT& dst, const EdgeT&, const WeightT& weight) const {
    sygraph::sync::atomicFetchAdd(new_rank + src, scaled_rank[dst] * prEdgeFactor<Weighted>(weight));
    return false;
  }
};

/**
 * @brief Represents an instance of the PageRank algorithm on a graph.
 *
 * The PRInstance struct holds the per-vertex USM arrays used by the power
 * iteration and precomputes the out-degrees on device.
 */
template<typename GraphType>
struct PRInstance {
  using vertex_t = typename GraphType::vertex_t;
  using edge_t = typename GraphType::edge_t;
  using weight_t = float;

  GraphType& G;
  const bool weighted; /**< Whether the edge weights are used. */
  float* rank;        /**< Current PageRank values, init 1/N (shared USM, read back by getRanks()). */
  float* new_rank;    /**< Per-iteration accumulator, Fill + atomic adds (device). */
  float* out_deg;     /**< Out-degree, = sum of out-edge weights if weighted (device). */
  float* inv_out_deg; /**< 1 / out_deg, 0 for sinks; precomputed (device). */
  float* dsum;        /**< Dangling-node mass scalar for the current iteration (shared). */
  float* delta;       /**< L-infinity convergence scalar for the current iteration (shared). */
  float  max_out_deg = 0.0f; /**< Max out-degree; power-law detection. */
  float* scaled_rank; /**< damping * rank * inv_out_deg, precomputed so push/pull read ONE array per edge instead of two (device). */

  PRInstance(GraphType& G, bool weighted) : G(G), weighted(weighted) {
    sycl::queue& queue = G.getQueue();
    size_t size = G.getVertexCount();

    rank        = memory::detail::memoryAlloc<float, memory::space::shared>(size, queue);
    new_rank    = memory::detail::memoryAlloc<float, memory::space::device>(size, queue);
    out_deg     = memory::detail::memoryAlloc<float, memory::space::device>(size, queue);
    inv_out_deg = memory::detail::memoryAlloc<float, memory::space::device>(size, queue);
    dsum        = memory::detail::memoryAlloc<float, memory::space::shared>(1, queue);
    delta       = memory::detail::memoryAlloc<float, memory::space::shared>(1, queue);
    scaled_rank = memory::detail::memoryAlloc<float, memory::space::device>(size, queue);

    const float base_score = 1.0f / static_cast<float>(size);
    queue.fill(rank,        base_score, size);
    queue.fill(new_rank,    0.0f,       size);
    queue.fill(out_deg,     0.0f,       size);
    queue.fill(inv_out_deg, 0.0f,       size);
    queue.fill(dsum,        0.0f,       1);
    queue.fill(delta,       0.0f,       1);
    queue.fill(scaled_rank, 0.0f,       size);
    queue.wait_and_throw();

    // Pre-compute out-degree (the sum of the out-edge weights if weighted) and its reciprocal.
    float* local_out_deg     = out_deg;
    float* local_inv_out_deg = inv_out_deg;
    auto graph_dev           = G.getDeviceGraph();
    auto* row_offsets        = graph_dev.getRowOffsets();
    auto* edge_values        = graph_dev.getValues();

    auto e = queue.submit([&](sycl::handler& cgh) {
      cgh.parallel_for(sycl::range<1>(size), [=](sycl::id<1> idx) {
        size_t v = idx[0];
        float eff = 0.0f;
        if (weighted) {
          for (auto e_idx = row_offsets[v]; e_idx < row_offsets[v + 1]; ++e_idx) { eff += static_cast<float>(edge_values[e_idx]); }
        } else {
          eff = static_cast<float>(graph_dev.getDegree(static_cast<vertex_t>(v)));
        }
        local_out_deg[v]     = eff;
        local_inv_out_deg[v] = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
      });
    });
    e.wait();
    sygraph::Profiler::addEvent(e, "PR::OutDegree");

    // Max out-degree for the topology-aware hybrid heuristic.
    {
      float* dev_max  = memory::detail::memoryAlloc<float, memory::space::shared>(1, queue);
      float* local_od = out_deg;
      queue.submit([&](sycl::handler& h) {
        auto red = sycl::reduction(dev_max, sycl::maximum<float>{},
                                   sycl::property::reduction::initialize_to_identity{});
        h.parallel_for(sycl::range<1>(size), red,
                       [=](sycl::id<1> i, auto& m) { m.combine(local_od[i]); });
      }).wait();
      max_out_deg = dev_max[0];
      memory::detail::releaseUSM(dev_max, queue);
    }
  }

  ~PRInstance() {
    sycl::queue& queue = G.getQueue();
    memory::detail::releaseUSM(rank,        queue);
    memory::detail::releaseUSM(new_rank,    queue);
    memory::detail::releaseUSM(out_deg,     queue);
    memory::detail::releaseUSM(inv_out_deg, queue);
    memory::detail::releaseUSM(dsum,        queue);
    memory::detail::releaseUSM(delta,       queue);
    memory::detail::releaseUSM(scaled_rank, queue);
  }
};

} // namespace detail

/**
 * @brief Represents the PageRank algorithm (direction-optimizing power iteration).
 *
 * Three traversals selected at runtime via the `direction` parameter:
 *   - push   : advance::vertices<workgroup_mapped> over outgoing edges (atomic add).
 *   - pull   : advance::frontier<pull_all, workgroup_mapped> over the inverse CSR.
 *   - hybrid : push for power-law graphs (or the first alpha fraction), else pull.
 *   - probe  : times push vs pull on the first two iterations and commits to the faster.
 *
 * @tparam GraphType The type of the graph on which the algorithm will be performed.
 */
template<typename GraphType>
class PR {
  using vertex_t = typename GraphType::vertex_t;
  using edge_t = typename GraphType::edge_t;
  using weight_t = float;

public:
  /**
   * @brief Constructs a PR object.
   * @param g The graph to rank. It must outlive this object.
   */
  PR(GraphType& g) : _g(g) {};

  /**
   * @brief Initializes the PR algorithm state. Call before run().
   *
   * @param weighted Whether rank is split in proportion to the edge weights (default: evenly among the out-edges). Weights must be non-negative.
   */
  void init(bool weighted = false) { _instance = std::make_unique<detail::PRInstance<GraphType>>(_g, weighted); }

  /**
   * @brief Frees the device state.
   */
  void reset() { _instance.reset(); }

  /**
   * @brief Runs the PageRank algorithm.
   *
   * Each iteration:
   *   (a) Fill    - new_rank[v] = (1-d+dsum)/N (teleportation + dangling base score;
   *                 dsum primed by InitialDangling, then refreshed by UpdateAndDangling).
   *   (b) Advance - distribute rank through edges (push or pull, see the class brief):
   *                 push: new_rank[dst] += scaled_rank[src]; pull: new_rank[src] += scaled_rank[dst].
   *   (c) UpdateAndDangling (fused) - copy new_rank -> rank, refresh scaled_rank,
   *                 compute the L-infinity delta and the next iteration's dangling mass.
   *   (d) Stop if delta < epsilon.
   *
   * @param direction The traversal direction (push, pull, hybrid, or probe).
   * @param damping   Damping factor (typically 0.85).
   * @param epsilon   Convergence threshold on the L-infinity norm of consecutive rank vectors (default 1e-6).
   * @param max_iter  Maximum number of iterations (default 100).
   * @param alpha     Hybrid: fraction of `max_iter` that uses push, on graphs that are not power-law.
   * @param beta      Unused (API compatibility).
   * @return The number of iterations, the direction of each, and the graph statistics used by `hybrid`.
   * @throws std::runtime_error if the PR instance is not initialized.
   */
  PRRunDetails run(pr_direction direction = pr_direction::push,
                   float damping = 0.85f,
                   float epsilon = 1e-6f,
                   int max_iter = 100,
                   float alpha = 0.5f,
                   float beta = 18.0f) {
    (void)beta;
    PRRunDetails details;
    if (!_instance) { throw std::runtime_error("PR instance not initialized"); }

    auto& G = _instance->G;
    sycl::queue& queue = G.getQueue();
    size_t N = G.getVertexCount();

    float* rank        = _instance->rank;
    float* new_rank    = _instance->new_rank;
    float* out_deg     = _instance->out_deg;
    float* inv_out_deg = _instance->inv_out_deg;
    float* dsum        = _instance->dsum;
    float* delta       = _instance->delta;
    float* scaled_rank = _instance->scaled_rank;
    const bool weighted = _instance->weighted;

    using load_balance_t  = sygraph::operators::load_balancer;
    using direction_t     = sygraph::operators::direction;
    using frontier_view_t = sygraph::frontier::frontier_view;

    // Fraction of iterations that use push in hybrid mode.
    const int push_iters = static_cast<int>(static_cast<float>(max_iter) * alpha);

    // Power-law graphs have a hub whose degree >> sqrt(N): pull causes an L1 hotspot
    // on hub destinations, so hybrid auto-selects push-only for them.
    const float max_od   = _instance->max_out_deg;
    const bool is_power_law = (max_od > std::sqrt(static_cast<float>(N)));
    details.power_law_detected = is_power_law;
    details.max_out_deg        = max_od;

    // Initialise scaled_rank from the starting rank (1/N); the fused update kernel
    // refreshes it each iteration thereafter.
    {
      auto e = queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(N), [=](sycl::id<1> idx) {
          size_t v = idx[0];
          scaled_rank[v] = damping * rank[v] * inv_out_deg[v];
        });
      });
      e.wait();
    }

    // InitialDangling: Prime dsum from the initial rank, for iteration 0's fill; the fused update
    // kernel computes dsum for every subsequent iteration.
    {
      auto e = queue.submit([&](sycl::handler& cgh) {
        auto red = sycl::reduction(dsum, sycl::plus<float>(),
                                   sycl::property::reduction::initialize_to_identity{});
        cgh.parallel_for(
            sycl::range<1>(N), red, [=](sycl::id<1> idx, auto& sum) {
              size_t v = idx[0];
              if (out_deg[v] == 0.0f) { sum += damping * rank[v]; }
            });
      });
      e.wait();
      sygraph::Profiler::addEvent(e, "PR::InitialDangling");
    }

    // Probe: time push (iter 0) vs pull (iter 1), then commit to the faster for the
    // remaining iterations; both probe iterations are real PR steps. If the run
    // converges before iter 1 the timing is unavailable, so the concentration
    // max_od * N / E (= max_od / avg_deg, hub extremeness) sets the DEFAULT
    // direction; the measured timing overrides it when available.
    const double probe_conc = (G.getEdgeCount() > 0)
        ? (static_cast<double>(max_od) * static_cast<double>(N)
           / static_cast<double>(G.getEdgeCount()))
        : 0.0;
    static constexpr double PROBE_CONC_THRESHOLD = 500.0;
    bool   probe_use_push = (probe_conc <= PROBE_CONC_THRESHOLD);  // overridden by timing when available
    bool   probe_decided  = false;
    double probe_push_ms  = 0.0, probe_pull_ms = 0.0;

    for (int iter = 0; iter < max_iter; ++iter) {

      // Decide direction for this iteration.
      bool use_push;
      if (direction == pr_direction::push)        { use_push = true; }
      else if (direction == pr_direction::pull)   { use_push = false; }
      else if (direction == pr_direction::hybrid) { use_push = is_power_law || (iter < push_iters); }
      else { // probe
        if      (iter == 0) { use_push = true;  }
        else if (iter == 1) { use_push = false; }
        else                { use_push = probe_use_push; }
      }
      if (use_push) { details.push_steps.insert(iter); }
      else          { details.pull_steps.insert(iter); }

      // Fill new_rank with the teleportation + dangling base score.
      {
        float base = (1.0f - damping + dsum[0]) / static_cast<float>(N);
        auto fill_e = queue.fill(new_rank, base, N);
        fill_e.wait();
        sygraph::Profiler::addEvent(fill_e, "PR::Fill");
      }

      // Edge contribution kernel (advance timed on the host for the probe).
      auto _adv_t0 = std::chrono::high_resolution_clock::now();
      if (use_push) {
        // Push: new_rank[dst] += scaled_rank[src] (* edge weight if weighted).
        auto push = [&](auto functor) {
          return sygraph::operators::advance::vertices<load_balance_t::workgroup_mapped>(G, std::move(functor));
        };
        auto e = weighted ? push(detail::PRPushFunctor<true>{scaled_rank, new_rank})
                          : push(detail::PRPushFunctor<false>{scaled_rank, new_rank});
        sygraph::Counters::label("push", iter);
        e.waitAndThrow();
        sygraph::Profiler::addEvent(e, "PR::Push");
        sygraph::Profiler::addVisitedEdges(G.getEdgeCount());
      } else {
        // Pull: advance::frontier<pull_all> visits EVERY vertex over the inverse CSR.
        // The explicit 4-arg form (dummy in AND out frontier) is kept DELIBERATELY
        // over the library's tidier 3-arg overload: the two are functionally
        // identical but instantiate different kernel symbols, and the 3-arg form
        // measured consistently slower pull on the weighted kernel (up to +30%
        // on soc-LiveJournal). Measured beats idiomatic.
        sygraph::frontier::Frontier<vertex_t, sygraph::frontier::frontier_type::none> fr_dummy;
        auto pull = [&](auto functor) {
          return sygraph::operators::advance::frontier<
              direction_t::pull_all,
              load_balance_t::workgroup_mapped,
              frontier_view_t::graph,
              frontier_view_t::graph>(G, fr_dummy, fr_dummy, std::move(functor));
        };
        auto e = weighted ? pull(detail::PRPullFunctor<true>{scaled_rank, new_rank})
                          : pull(detail::PRPullFunctor<false>{scaled_rank, new_rank});
        sygraph::Counters::label("pull", iter);
        e.waitAndThrow();
        sygraph::Profiler::addEvent(e, "PR::Pull");
        sygraph::Profiler::addVisitedEdges(G.getEdgeCount());
      }

      // Probe: record the advance time of iter 0 (push) and iter 1 (pull); after the
      // two samples, commit to the faster direction for iter >= 2.
      if (direction == pr_direction::probe && !probe_decided) {
        auto _adv_t1 = std::chrono::high_resolution_clock::now();
        double _ms = std::chrono::duration<double, std::milli>(_adv_t1 - _adv_t0).count();
        if      (iter == 0) { probe_push_ms = _ms; }
        else if (iter == 1) { probe_pull_ms = _ms;
                              probe_use_push = (probe_push_ms <= probe_pull_ms);
                              probe_decided  = true; }
      }

      // Fused update + dangling in one pass over the rank array:
      //   delta   = max_v |new_rank[v] - rank[v]|
      //   rank[v] = new_rank[v]; scaled_rank refreshed
      //   dsum    = dangling mass of the new rank (for the next iteration's fill)
      // Stays a raw kernel: needs TWO simultaneous sycl::reductions (max + plus),
      // which the library compute::reduce (single reduction, mlb frontier only)
      // cannot express.
      {
        auto e = queue.submit([&](sycl::handler& cgh) {
          auto red_delta = sycl::reduction(delta, sycl::maximum<float>(),
                                           sycl::property::reduction::initialize_to_identity{});
          auto red_dsum  = sycl::reduction(dsum, sycl::plus<float>(),
                                           sycl::property::reduction::initialize_to_identity{});
          cgh.parallel_for(
              sycl::range<1>(N), red_delta, red_dsum,
              [=](sycl::id<1> idx, auto& max_val, auto& sum_val) {
                size_t v = idx[0];
                float old_v = rank[v];
                float new_v = new_rank[v];
                rank[v] = new_v;
                scaled_rank[v] = damping * new_v * inv_out_deg[v];
                float diff = new_v - old_v;
                max_val.combine((diff < 0.0f) ? -diff : diff);
                if (out_deg[v] == 0.0f) { sum_val.combine(damping * new_v); }
              });
        });
        e.wait();
        sygraph::Profiler::addEvent(e, "PR::UpdateAndDangling");
      }

      // Convergence check (L-infinity norm).
      ++details.iterations;
      if (delta[0] < epsilon) { break; }
    }

    return details;
  }

  /**
   * @brief Returns the PageRank value of a single vertex.
   * @param vertex The vertex.
   */
  float getRank(size_t vertex) const {
    float val;
    _instance->G.getQueue().copy(_instance->rank + vertex, &val, 1).wait();
    return val;
  }

  /**
   * @brief Returns the PageRank values for all vertices. They sum to 1.
   */
  std::vector<float> getRanks() const {
    std::vector<float> ranks(_instance->G.getVertexCount());
    sycl::queue& queue = _instance->G.getQueue();
    queue.copy(_instance->rank, ranks.data(), ranks.size()).wait();
    return ranks;
  }

private:
  GraphType& _g;
  std::unique_ptr<detail::PRInstance<GraphType>> _instance;
};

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
 * sygraph::algorithms::HypergraphPR pr{H};
 * pr.init();
 * pr.run();
 * auto ranks = pr.getRanks();
 * @endcode
 */
template<typename HypergraphT, typename RankT = float>
class HypergraphPR {
  using vertex_t = typename HypergraphT::vertex_t;
  using weight_t = typename HypergraphT::weight_t;

public:
  explicit HypergraphPR(HypergraphT& H) : _h(H) {}

  ~HypergraphPR() { release(); }

  HypergraphPR(const HypergraphPR&) = delete;
  HypergraphPR& operator=(const HypergraphPR&) = delete;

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
    if (_rank == nullptr) { throw std::runtime_error("HypergraphPR instance not initialized"); }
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

      auto ev = q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(n), sycl::reduction(dangling, sycl::plus<RankT>()), [=](sycl::id<1> i, auto& sum) {
          if (degree[i] == RankT(0)) { sum += rank[i]; }
        });
      });
      ev.wait();
      sygraph::Profiler::addEvent(ev, "HypergraphPR::Dangling");

      if (m > 0) {
        ev = q.parallel_for(sycl::range<1>(m), [=](sycl::id<1> i) {
          auto e = static_cast<vertex_t>(i[0]);
          size_t card = csc.getDegree(e);
          RankT sum = 0;
          for (auto it = csc.begin(e); it != csc.end(e); ++it) {
            if (degree[*it] > RankT(0)) { sum += rank[*it] / degree[*it]; }
          }
          RankT w = hw ? static_cast<RankT>(hw[e]) : RankT(1);
          erank[e] = card > 0 ? w * sum / static_cast<RankT>(card) : RankT(0);
        });
        ev.wait();
        sygraph::Profiler::addEvent(ev, "HypergraphPR::Hyperedges");
      }

      const RankT base = (RankT(1) - d) * inv_n + d * (*dangling) * inv_n;
      ev = q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(n), sycl::reduction(delta, sycl::plus<RankT>()), [=](sycl::id<1> i, auto& diff) {
          auto v = static_cast<vertex_t>(i[0]);
          RankT sum = 0;
          for (auto it = csr.begin(v); it != csr.end(v); ++it) { sum += erank[*it]; }
          RankT r = base + d * sum;
          next[v] = r;
          diff += sycl::fabs(r - rank[v]);
        });
      });
      ev.wait();
      sygraph::Profiler::addEvent(ev, "HypergraphPR::Vertices");

      std::swap(_rank, _next);
      ++iter;
      if (*delta < _tolerance) { break; }
    }
    return iter;
  }

  /// @brief The rank of every vertex. Ranks sum to 1.
  std::vector<RankT> getRanks() const {
    if (_rank == nullptr) { throw std::runtime_error("HypergraphPR instance not initialized"); }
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
} // namespace sygraph
