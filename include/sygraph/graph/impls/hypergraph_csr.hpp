/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <sycl/sycl.hpp>

#include <sygraph/formats/csr.hpp>
#include <sygraph/formats/incidence.hpp>
#include <sygraph/graph/hypergraph.hpp>
#include <sygraph/graph/impls/side_view.hpp>
#include <sygraph/graph/properties.hpp>
#include <sygraph/graph/storage/csr_storage.hpp>
#include <sygraph/utils/memory.hpp>

namespace sygraph {
namespace graph {
namespace detail {

/**
 * @brief A hypergraph stored as its incidence matrix H (n vertices x m hyperedges), in CSR and in CSC form.
 *
 * Created by graph::build::fromIncidence(). The CSR of H lists, for each vertex, its hyperedges; the CSC lists, for each
 * hyperedge, its vertices. Both are sorted and both carry the pin weights. The two side views, vertices() and
 * hyperedges(), present each form to the operators as a graph.
 *
 * Move-only; it must not outlive its queue.
 *
 * @tparam Space The memory space of the device arrays.
 * @tparam IndexT The type of vertex and hyperedge ids (one type, so vertex and hyperedge frontiers share a type).
 * @tparam OffsetT The type of pin ids. Must equal `IndexT`, as for graphs.
 * @tparam ValueT The type of pin and hyperedge weights.
 */
template<memory::space Space, typename IndexT, typename OffsetT, typename ValueT>
class HypergraphCSR : public Hypergraph<IndexT, OffsetT, ValueT> {
  static_assert(std::is_same_v<IndexT, OffsetT>,
                "HypergraphCSR requires the same type for IndexT and OffsetT: the device kernels address elements and pins with "
                "the same 32-bit integer type.");

public:
  using vertex_t = IndexT;    ///< The type of vertex ids.
  using hyperedge_t = IndexT; ///< The type of hyperedge ids.
  using edge_t = OffsetT;     ///< The type of pin ids.
  using weight_t = ValueT;    ///< The type of weights.
  using side_view_t = SideView<IndexT, OffsetT, ValueT>;
  using incidence_t = formats::Incidence<ValueT, IndexT, OffsetT>;

  /**
   * @brief Copies the incidence matrix and its transpose to USM memory.
   * @param properties The hypergraph's properties; `weighted_hyperedges` is also set when `incidence` carries weights.
   * @throws std::runtime_error if the hyperedge weights have the wrong size.
   * @throws std::out_of_range if a pin refers to a hyperedge not below `incidence.n_hyperedges`.
   */
  HypergraphCSR(sycl::queue& q, incidence_t incidence, HypergraphProperties properties = {})
      : Hypergraph<IndexT, OffsetT, ValueT>(withHyperedgeWeights(incidence, properties)), _queue(q), _incidence(std::move(incidence.pins)), _transposed(_incidence.invert(incidence.n_hyperedges)) {
    if (!incidence.hyperedge_weights.empty() && incidence.hyperedge_weights.size() != incidence.n_hyperedges) {
      throw std::runtime_error("HypergraphCSR: expected one weight per hyperedge");
    }
    _vertex_storage = storage_t(_queue, _incidence);
    _hyperedge_storage = storage_t(_queue, _transposed);
    _vertices = side_view_t(_queue, _vertex_storage.view(), _hyperedge_storage.view());
    _hyperedges = side_view_t(_queue, _hyperedge_storage.view(), _vertex_storage.view());

    if (!incidence.hyperedge_weights.empty()) {
      _hyperedge_weights = memory::detail::memoryAlloc<ValueT, Space>(incidence.hyperedge_weights.size(), _queue);
      _queue.copy(incidence.hyperedge_weights.data(), _hyperedge_weights, incidence.hyperedge_weights.size()).wait();
    }
  }

  HypergraphCSR(const HypergraphCSR&) = delete;
  HypergraphCSR& operator=(const HypergraphCSR&) = delete;
  HypergraphCSR& operator=(HypergraphCSR&&) = delete;

  HypergraphCSR(HypergraphCSR&& other) noexcept
      : Hypergraph<IndexT, OffsetT, ValueT>(other), _queue(other._queue), _incidence(std::move(other._incidence)), _transposed(std::move(other._transposed)),
        _vertex_storage(std::move(other._vertex_storage)), _hyperedge_storage(std::move(other._hyperedge_storage)), _vertices(other._vertices),
        _hyperedges(other._hyperedges), _hyperedge_weights(other._hyperedge_weights) {
    other._vertices = {};
    other._hyperedges = {};
    other._hyperedge_weights = nullptr;
  }

  ~HypergraphCSR() { memory::detail::releaseUSM(_hyperedge_weights, _queue); }

  /// @brief The vertex side: rows are vertices, neighbours are hyperedges.
  side_view_t& vertices() { return _vertices; }
  const side_view_t& vertices() const { return _vertices; }

  /// @brief The hyperedge side: rows are hyperedges, neighbours are vertices.
  side_view_t& hyperedges() { return _hyperedges; }
  const side_view_t& hyperedges() const { return _hyperedges; }

  sycl::queue& getQueue() const { return _queue; }

  /// @brief Number of vertices, n.
  size_t getVertexCount() const override { return _incidence.getRowOffsetsSize(); }

  /// @brief Number of hyperedges, m.
  size_t getHyperedgeCount() const override { return _transposed.getRowOffsetsSize(); }

  /// @brief Number of pins (vertex, hyperedge) incidences, p.
  size_t getPinCount() const override { return _incidence.getNumNonzeros(); }

  /// @brief Number of hyperedges that contain vertex `v`.
  size_t getDegree(vertex_t v) const override { return _incidence.getRowOffsets()[v + 1] - _incidence.getRowOffsets()[v]; }

  /// @brief Number of vertices of hyperedge `e`.
  size_t getCardinality(hyperedge_t e) const override {
    return _transposed.getRowOffsets()[e + 1] - _transposed.getRowOffsets()[e];
  }

  /// @brief Device pointer to one weight per hyperedge, or nullptr when the hypergraph has none.
  ValueT* getHyperedgeWeights() const { return _hyperedge_weights; }

  /// @brief Host copy of H as CSR (rows are vertices).
  const formats::CSR<ValueT, IndexT, OffsetT>& getIncidence() const { return _incidence; }

  /// @brief Host copy of the transpose of H, i.e. its CSC (rows are hyperedges).
  const formats::CSR<ValueT, IndexT, OffsetT>& getTransposedIncidence() const { return _transposed; }

private:
  using storage_t = graph::detail::CSRStorage<Space, IndexT, OffsetT, ValueT>;

  /// @brief `properties`, with `weighted_hyperedges` set when the incidence carries hyperedge weights.
  static HypergraphProperties withHyperedgeWeights(const incidence_t& incidence, HypergraphProperties properties) {
    if (!incidence.hyperedge_weights.empty()) { properties.weighted_hyperedges = true; }
    return properties;
  }

  sycl::queue& _queue;
  formats::CSR<ValueT, IndexT, OffsetT> _incidence;
  formats::CSR<ValueT, IndexT, OffsetT> _transposed;
  storage_t _vertex_storage;
  storage_t _hyperedge_storage;
  side_view_t _vertices;
  side_view_t _hyperedges;
  ValueT* _hyperedge_weights = nullptr;
};

} // namespace detail
} // namespace graph
} // namespace sygraph
