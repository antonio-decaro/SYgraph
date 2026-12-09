/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "sygraph/graph/graph.hpp"
#include <sygraph/formats/csr.hpp>
#include <sygraph/graph/impls/graph_csr_device.hpp>
#include <sygraph/graph/storage/csr_storage.hpp>
#include <sygraph/utils/memory.hpp>

#include <type_traits>

namespace sygraph {
namespace graph {
namespace detail {

/**
 * @brief A graph in Compressed Sparse Row (CSR) format, stored in USM memory.
 *
 * Created by graph::build::fromCSR(). Owns the device copies of the CSR (and, for directed graphs, of its transpose)
 * and a host copy of the CSR. Move-only; it must not outlive its queue.
 *
 * @tparam Space The memory space of the graph's arrays.
 * @tparam IndexT The type used to represent vertices.
 * @tparam OffsetT The type used to represent edges. Must be the same type as `IndexT`, enforced by a `static_assert`.
 * @tparam ValueT The type used to represent edge weights.
 */
template<memory::space Space, typename IndexT, typename OffsetT, typename ValueT>
class GraphCSR : public Graph<IndexT, OffsetT, ValueT> {
  static_assert(std::is_same_v<IndexT, OffsetT>,
                "GraphCSR requires the same type for IndexT and OffsetT: the device kernels address vertices and edges with "
                "the same 32-bit integer type. Build the CSR as formats::CSR<ValueT, T, T>.");

public:
  using vertex_t = IndexT; ///< The type used to represent vertices of the graph.
  using edge_t = OffsetT;  ///< The type used to represent edges of the graph.
  using weight_t = ValueT; ///< The type used to represent weights of the graph.

  /**
   * @brief Copies a CSR matrix to USM memory.
   * @param q The SYCL queue to be used for memory operations.
   * @param csr The CSR format of the graph.
   * @param properties The properties of the graph.
   */
  GraphCSR(sycl::queue& q, const formats::CSR<ValueT, IndexT, OffsetT>& csr, Properties properties)
      : Graph<IndexT, OffsetT, ValueT>(properties), _queue(q), _csr(csr) {
    initializeGraphStorage(properties);
  }

  /// @brief As the copying constructor, but takes ownership of the host CSR.
  GraphCSR(sycl::queue& q, formats::CSR<ValueT, IndexT, OffsetT>&& csr, Properties properties)
      : Graph<IndexT, OffsetT, ValueT>(properties), _queue(q), _csr(std::move(csr)) {
    initializeGraphStorage(properties);
  }

  GraphCSR(const GraphCSR&) = delete;
  GraphCSR& operator=(const GraphCSR&) = delete;

  GraphCSR(GraphCSR&& other) noexcept
      : Graph<IndexT, OffsetT, ValueT>(other.getProperties()), _queue(other._queue), _csr(std::move(other._csr)), _storage(std::move(other._storage)),
        _inverse_storage(std::move(other._inverse_storage)), _device_graph(other._device_graph), _inverse_device_graph(other._inverse_device_graph) {
    other._device_graph = {};
    other._inverse_device_graph = {};
  }

  GraphCSR& operator=(GraphCSR&&) = delete;

  /// @brief Frees the graph's USM memory (owned by its CSRStorage members).
  ~GraphCSR() = default;

  /// @brief Returns the device view of the graph (outgoing edges), for use inside kernels.
  auto& getDeviceGraph() { return _device_graph; }

  /// @brief Returns the device view of the transposed graph (incoming edges). For undirected graphs, same as getDeviceGraph().
  auto& getInverseDeviceGraph() { return _inverse_device_graph; }

  /* Override superclass methods */

  /**
   * @brief Returns the number of vertices in the graph.
   * @return The number of vertices.
   */
  size_t getVertexCount() const override { return _device_graph.getVertexCount(); }

  /**
   * @brief Returns the number of possible edge destinations. A graph is square, so this is the vertex count; the
   *        advance operator uses it to size pull launches, which also run on rectangular adjacencies.
   */
  size_t getDestinationCount() const { return getVertexCount(); }

  /**
   * @brief Returns the number of edges in the graph.
   * @return The number of edges.
   */
  size_t getEdgeCount() const override { return _device_graph.getEdgeCount(); }

  /**
   * @brief Returns the number of neighbors (out degree) of a vertex in the graph.
   * @param vertex The vertex.
   * @return The number of neighbors.
   */
  size_t getDegree(vertex_t vertex) const override {
    if constexpr (Space == memory::space::device) {
      return _csr.getRowOffsets()[vertex + 1] - _csr.getRowOffsets()[vertex];
    } else {
      return _device_graph.getDegree(vertex);
    }
  }

  /**
   * @brief Returns the edge id of the first out-edge of a vertex, i.e. its row offset.
   * @param vertex The vertex.
   * @return The id of the first out-edge.
   */
  edge_t getFirstEdge(vertex_t vertex) const override {
    if constexpr (Space == memory::space::device) {
      return _csr.getRowOffsets()[vertex];
    } else {
      return _device_graph.getFirstEdge(vertex);
    }
  }

  /// @brief Returns the source vertex of an edge (binary search over the row offsets).
  vertex_t getSourceVertex(edge_t edge) const override {
    if constexpr (Space == memory::space::device) {
      // binary search
      vertex_t low = 0;
      vertex_t high = _csr.getRowOffsetsSize() - 1;
      while (low <= high) {
        vertex_t mid = low + ((high - low) / 2);
        if (_csr.getRowOffsets()[mid] <= edge && edge < _csr.getRowOffsets()[mid + 1]) { return mid; }
        if (_csr.getRowOffsets()[mid] > edge) {
          high = mid - 1;
        } else {
          low = mid + 1;
        }
      }
      return _csr.getRowOffsetsSize();
    } else {
      return _device_graph.getSourceVertex(edge);
    }
  }

  /// @brief Returns the destination vertex of an edge.
  vertex_t getDestinationVertex(edge_t edge) const override {
    if constexpr (Space == memory::space::device) {
      return _csr.getColumnIndices()[edge];
    } else {
      return _device_graph.getDestinationVertex(edge);
    }
  }

  /// @brief Returns the weight of an edge.
  weight_t getEdgeWeight(edge_t edge) const override {
    if constexpr (Space == memory::space::device) {
      return _csr.getValues()[edge];
    } else {
      return _device_graph.getEdgeWeight(edge);
    }
  }

  /* Getters and Setters for CSR Graph */

  /**
   * @brief Returns the size of the row offsets array, i.e. the number of vertices plus one.
   * @return The number of row offsets.
   */
  IndexT getOffsetsSize() const { return _device_graph.getVertexCount() + 1; }

  /**
   * @brief Returns the number of non-zero values in the graph.
   * @return The number of non-zero values.
   */
  OffsetT getValuesSize() const { return _device_graph.getEdgeCount(); }

  /**
   * @brief Returns a pointer to the column indices of the graph.
   *
   * The pointer is host-accessible: for a `device` graph it points into the host copy of the CSR, otherwise into the
   * USM arrays.
   * @return A pointer to the column indices.
   */
  IndexT* getColumnIndices() {
    if constexpr (Space == memory::space::device) {
      return _csr.getColumnIndices().data();
    } else {
      return _device_graph.getColumnIndices();
    }
  }

  /**
   * @brief Returns a constant pointer to the column indices of the graph.
   *
   * The pointer is host-accessible: for a `device` graph it points into the host copy of the CSR, otherwise into the
   * USM arrays.
   * @return A constant pointer to the column indices.
   */
  const IndexT* getColumnIndices() const {
    if constexpr (Space == memory::space::device) {
      return _csr.getColumnIndices().data();
    } else {
      return _device_graph.getColumnIndices();
    }
  }

  /**
   * @brief Returns a pointer to the row offsets of the graph.
   *
   * The pointer is host-accessible: for a `device` graph it points into the host copy of the CSR, otherwise into the
   * USM arrays.
   * @return A pointer to the row offsets.
   */
  OffsetT* getRowOffsets() {
    if constexpr (Space == memory::space::device) {
      return _csr.getRowOffsets().data();
    } else {
      return _device_graph.getRowOffsets();
    }
  }

  /**
   * @brief Returns a constant pointer to the row offsets of the graph.
   *
   * The pointer is host-accessible: for a `device` graph it points into the host copy of the CSR, otherwise into the
   * USM arrays.
   * @return A constant pointer to the row offsets.
   */
  const OffsetT* getRowOffsets() const {
    if constexpr (Space == memory::space::device) {
      return _csr.getRowOffsets().data();
    } else {
      return _device_graph.getRowOffsets();
    }
  }

  /**
   * @brief Returns a pointer to the non-zero values of the graph.
   *
   * The pointer is host-accessible: for a `device` graph it points into the host copy of the CSR, otherwise into the
   * USM arrays.
   * @return A pointer to the non-zero values.
   */
  ValueT* getValues() {
    if constexpr (Space == memory::space::device) {
      return _csr.getValues().data();
    } else {
      return _device_graph.getValues();
    }
  }

  /**
   * @brief Returns a constant pointer to the non-zero values of the graph.
   *
   * The pointer is host-accessible: for a `device` graph it points into the host copy of the CSR, otherwise into the
   * USM arrays.
   * @return A constant pointer to the non-zero values.
   */
  const ValueT* getValues() const {
    if constexpr (Space == memory::space::device) {
      return _csr.getValues().data();
    } else {
      return _device_graph.getValues();
    }
  }


  /**
   * Returns the count of intersections between the source vertex and the destination vertex.
   *
   * @param src The source vertex.
   * @param dst The destination vertex.
   * @param func The function to be called for each intersection vertex.
   * @return The count of intersections.
   */
  const size_t getIntersectionCount(const vertex_t& src, const vertex_t& dst, std::function<void(vertex_t)> func) const {
    return _device_graph.getIntersectionCount(src, dst, func);
  }

  /**
   * @brief Returns the SYCL queue associated with the graph.
   * @return The SYCL queue.
   */
  sycl::queue& getQueue() const { return _queue; }

private:
  void initializeGraphStorage(const Properties& properties) {
    _storage = storage_t(_queue, _csr);
    _device_graph = _storage.view();

    if (properties.directed) {
      _inverse_storage = storage_t(_queue, _csr.invert());
      _inverse_device_graph = _inverse_storage.view();
    } else {
      _inverse_device_graph = _device_graph;
    }
  }

  using storage_t = CSRStorage<Space, IndexT, OffsetT, ValueT>;

  sycl::queue& _queue; ///< The SYCL queue associated with the graph.
  formats::CSR<ValueT, IndexT, OffsetT> _csr;
  storage_t _storage;         ///< Owns the outgoing edges.
  storage_t _inverse_storage; ///< Owns the incoming edges of a directed graph; empty for undirected graphs.
  GraphCSRDevice<IndexT, OffsetT, ValueT> _device_graph{};
  GraphCSRDevice<IndexT, OffsetT, ValueT> _inverse_device_graph{};
};
} // namespace detail
} // namespace graph
} // namespace sygraph
