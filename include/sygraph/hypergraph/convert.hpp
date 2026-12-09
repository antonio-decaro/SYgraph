/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <utility>
#include <vector>

#include <sygraph/formats/csr.hpp>
#include <sygraph/graph/build.hpp>
#include <sygraph/graph/properties.hpp>
#include <sygraph/hypergraph/hypergraph.hpp>

namespace sygraph {
namespace hypergraph {

/**
 * @brief Returns the bipartite (star expansion) graph of a hypergraph, as an undirected GraphCSR.
 *
 * Vertex v keeps id v; hyperedge e gets id n + e. Each pin (v, e) becomes the edges v -> n + e and n + e -> v, with the
 * pin weight. Every graph algorithm runs on the result, which makes it a reference for hypergraph algorithms: a
 * hypergraph BFS level is half the bipartite BFS distance, and hypergraph connected components are the bipartite ones
 * restricted to the first n ids.
 */
template<memory::space Space, typename IndexT, typename OffsetT, typename ValueT>
auto toBipartiteGraph(const Hypergraph<Space, IndexT, OffsetT, ValueT>& H) {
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
  return graph::build::fromCSR<Space>(H.getQueue(), std::move(csr), props);
}

} // namespace hypergraph
} // namespace sygraph
