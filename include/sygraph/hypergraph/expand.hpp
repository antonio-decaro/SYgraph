/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <utility>

#include <sygraph/frontier/frontier.hpp>
#include <sygraph/operators/advance/advance.hpp>
#include <sygraph/operators/config.hpp>
#include <sygraph/sycl/event.hpp>

namespace sygraph {
namespace hypergraph {

/**
 * @brief Two push hops, vertices -> hyperedges -> vertices, with the existing advance operator.
 *
 * Runs `advance::frontier` on H.vertices() from `vin` into `ef` with `on_hyperedge(v, e, pin, w)`, then on
 * H.hyperedges() from `ef` into `vout` with `on_vertex(e, v, pin, w)`. Each functor returns true to insert its
 * destination. `ef` is a caller-owned hyperedge frontier (built from H.hyperedges()); it is cleared before returning, so
 * it can be reused across calls without reallocating.
 *
 * @tparam VertexLb Load balancer for the vertex-to-hyperedge hop.
 * @tparam HyperedgeLb Load balancer for the hyperedge-to-vertex hop. Hyperedge cardinalities are usually more skewed than
 *         vertex degrees, so a balancing strategy (the default) matters most here.
 * The functors are taken by value: the advance kernels capture their functor by value and reject lvalue references, so
 * callers can pass the same named lambda on every iteration.
 *
 * @return The event of the second hop, already waited on.
 */
template<operators::load_balancer VertexLb = operators::load_balancer::workgroup_mapped,
         operators::load_balancer HyperedgeLb = operators::load_balancer::workgroup_mapped,
         typename HypergraphT,
         typename T,
         frontier::frontier_type FT,
         typename OnHyperedgeT,
         typename OnVertexT>
sygraph::Event expand(HypergraphT& H,
                      frontier::Frontier<T, FT>& vin,
                      frontier::Frontier<T, FT>& ef,
                      frontier::Frontier<T, FT>& vout,
                      OnHyperedgeT on_hyperedge,
                      OnVertexT on_vertex) {
  using fv = frontier::frontier_view;
  operators::advance::frontier<VertexLb, fv::vertex, fv::vertex>(H.vertices(), vin, ef, std::move(on_hyperedge)).waitAndThrow();
  auto e = operators::advance::frontier<HyperedgeLb, fv::vertex, fv::vertex>(H.hyperedges(), ef, vout, std::move(on_vertex));
  e.waitAndThrow();
  ef.clear();
  return e;
}

} // namespace hypergraph
} // namespace sygraph
