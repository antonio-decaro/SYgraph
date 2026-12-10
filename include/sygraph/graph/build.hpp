/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <sycl/sycl.hpp>

#include <utility>
#include <vector>

#include <sygraph/formats/csr.hpp>
#include <sygraph/formats/incidence.hpp>
#include <sygraph/graph/graph.hpp>
#include <sygraph/graph/hypergraph.hpp>
#include <sygraph/graph/impls/graph_csr.hpp>
#include <sygraph/graph/impls/hypergraph_csr.hpp>
#include <sygraph/graph/properties.hpp>
#include <sygraph/utils/memory.hpp>

namespace sygraph {
namespace graph {
/**
 * @brief Functions that build device graphs.
 */
namespace build {

/**
 * @brief Constructs a device graph from a CSR (Compressed Sparse Row) matrix.
 *
 * The CSR arrays are copied to USM memory in the given space. If `properties.directed` is true, the transposed CSR is
 * built and copied as well, for pull-direction operators. The returned graph keeps a host copy of the CSR, so host-side
 * queries work in every memory space.
 *
 * The graph is move-only, must not outlive `q`, and frees its device memory when destroyed.
 *
 * @code
 * sycl::queue q{sycl::gpu_selector_v};
 * auto G = sygraph::graph::build::fromCSR<sygraph::memory::space::device>(q, csr, properties);
 * @endcode
 *
 * @tparam Space The memory space where the graph will be allocated.
 * @tparam IndexT The type of the indices in the CSR format.
 * @tparam OffsetT The type of the offsets in the CSR format. Must be the same type as `IndexT` (enforced by a
 *         `static_assert` in detail::GraphCSR).
 * @tparam ValueT The type of the values in the CSR format.
 * @param q The SYCL queue to be used for graph operations.
 * @param csr The CSR format representation of the graph.
 * @param properties Optional properties for the graph.
 * @return A graph constructed from the given CSR format.
 */
template<memory::space Space, typename IndexT, typename OffsetT, typename ValueT>
auto fromCSR(sycl::queue& q, const sygraph::formats::CSR<ValueT, IndexT, OffsetT>& csr, graph::Properties properties = graph::Properties()) {
  using GraphT = detail::GraphCSR<Space, IndexT, OffsetT, ValueT>;
  return GraphT{q, csr, properties};
};

/**
 * @brief Constructs a device graph from a CSR matrix, taking ownership of it to avoid a copy of the host arrays.
 *
 * @see fromCSR(sycl::queue&, const sygraph::formats::CSR<ValueT, IndexT, OffsetT>&, graph::Properties)
 */
template<memory::space Space, typename IndexT, typename OffsetT, typename ValueT>
auto fromCSR(sycl::queue& q, sygraph::formats::CSR<ValueT, IndexT, OffsetT>&& csr, graph::Properties properties = graph::Properties()) {
  using GraphT = detail::GraphCSR<Space, IndexT, OffsetT, ValueT>;
  return GraphT{q, std::move(csr), properties};
};

/**
 * @brief Builds a hypergraph from its incidence matrix, as produced by the readers in io/read_incidence.hpp.
 *
 * The incidence is stored twice on the device: as CSR (vertex side) and CSC (hyperedge side). The result exposes them as
 * `vertices()` and `hyperedges()`, which every operator accepts like a graph. Mirrors fromCSR(): the reader reports the
 * properties through its out-parameter, and they are passed here.
 *
 * @code
 * sygraph::graph::HypergraphProperties properties;
 * auto incidence = sygraph::io::incidence::fromHgr<float, uint, uint>(file, &properties);
 * auto H = sygraph::graph::build::fromIncidence<sygraph::memory::space::device>(q, std::move(incidence), properties);
 * @endcode
 */
template<memory::space Space, typename ValueT, typename IndexT, typename OffsetT>
auto fromIncidence(sycl::queue& q,
                   sygraph::formats::Incidence<ValueT, IndexT, OffsetT> incidence,
                   graph::HypergraphProperties properties = graph::HypergraphProperties()) {
  using HypergraphT = detail::HypergraphCSR<Space, IndexT, OffsetT, ValueT>;
  return HypergraphT{q, std::move(incidence), properties};
}

/**
 * @brief Returns the bipartite (star expansion) graph of a hypergraph, as an undirected GraphCSR.
 *
 * Vertex v keeps id v; hyperedge e gets id n + e. Each pin (v, e) becomes the edges v -> n + e and n + e -> v, with the
 * pin weight. Every graph algorithm runs on the result, which makes it a reference for hypergraph algorithms: a
 * hypergraph BFS level is half the bipartite BFS distance, and hypergraph connected components are the bipartite ones
 * restricted to the first n ids.
 */
template<memory::space Space, typename IndexT, typename OffsetT, typename ValueT>
auto toBipartiteGraph(const detail::HypergraphCSR<Space, IndexT, OffsetT, ValueT>& H) {
  const auto& h = H.getIncidence();
  const auto& ht = H.getTransposedIncidence();
  const size_t n = H.getVertexCount();
  const size_t m = H.getHyperedgeCount();
  const size_t p = H.getPinCount();

  std::vector<OffsetT> offsets(n + m + 1, 0);
  std::vector<IndexT> columns;
  std::vector<ValueT> values;
  columns.reserve(2 * p);
  values.reserve(2 * p);

  for (size_t v = 0; v < n; ++v) {
    for (OffsetT i = h.getRowOffsets()[v]; i < h.getRowOffsets()[v + 1]; ++i) {
      columns.push_back(static_cast<IndexT>(n + h.getColumnIndices()[i]));
      values.push_back(h.getValues()[i]);
    }
    offsets[v + 1] = static_cast<OffsetT>(columns.size());
  }
  for (size_t e = 0; e < m; ++e) {
    for (OffsetT i = ht.getRowOffsets()[e]; i < ht.getRowOffsets()[e + 1]; ++i) {
      columns.push_back(ht.getColumnIndices()[i]);
      values.push_back(ht.getValues()[i]);
    }
    offsets[n + e + 1] = static_cast<OffsetT>(columns.size());
  }

  formats::CSR<ValueT, IndexT, OffsetT> csr(std::move(offsets), std::move(columns), std::move(values));
  graph::Properties props;
  props.directed = false;
  props.weighted = H.getProperties().weighted_pins;
  return fromCSR<Space>(H.getQueue(), std::move(csr), props);
}

} // namespace build
} // namespace graph
} // namespace sygraph
