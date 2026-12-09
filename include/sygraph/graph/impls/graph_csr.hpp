/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "sygraph/graph/graph.hpp"
#include <sygraph/formats/csr.hpp>
#include <sygraph/utils/memory.hpp>

#include <type_traits>

namespace sygraph {
namespace graph {
namespace detail {

/**
 * @brief Device view of a CSR graph, returned by GraphCSR::getDeviceGraph() and GraphCSR::getInverseDeviceGraph().
 *
 * A trivially copyable handle holding raw USM pointers. Capture it by value in kernels and operator functors. It does
 * not own its memory: it is valid only while the GraphCSR it came from is alive.
 *
 * @tparam IndexT The type used to represent vertices.
 * @tparam OffsetT The type used to represent edges.
 * @tparam ValueT The type used to represent weights.
 */
template<typename IndexT, typename OffsetT, typename ValueT>
class GraphCSRDevice {
public:
  using vertex_t = IndexT; ///< The type used to represent vertices of the graph.
  using edge_t = OffsetT;  ///< The type used to represent edges of the graph.
  using weight_t = ValueT; ///< The type used to represent weights of the graph.

  /// @brief Iterator over the neighbours of a vertex. Dereferencing yields the neighbour; getIndex() the edge id.
  struct NeighborIterator {
    NeighborIterator(IndexT* start_ptr, IndexT* ptr) : _start_ptr(start_ptr), _ptr(ptr) {}

    SYCL_EXTERNAL inline IndexT operator*() const { return *_ptr; }

    SYCL_EXTERNAL inline NeighborIterator& operator++() {
      ++_ptr;
      return *this;
    }

    SYCL_EXTERNAL inline NeighborIterator operator+(int n) const {
      NeighborIterator tmp = *this;
      tmp._ptr += n;
      return tmp;
    }

    SYCL_EXTERNAL inline bool operator==(const NeighborIterator& other) const { return _ptr == other._ptr; }

    SYCL_EXTERNAL inline bool operator!=(const NeighborIterator& other) const { return _ptr != other._ptr; }

    SYCL_EXTERNAL inline edge_t getIndex() const { return static_cast<edge_t>(_ptr - _start_ptr); }

    IndexT* _ptr;
    IndexT* _start_ptr;
  };

  /**
   * @brief Returns the number of vertices in the graph.
   * @return The number of vertices.
   */
  SYCL_EXTERNAL inline size_t getVertexCount() const { return _n_rows; }

  /**
   * @brief Returns the number of edges in the graph.
   * @return The number of edges.
   */
  SYCL_EXTERNAL inline size_t getEdgeCount() const { return _n_nonzeros; }

  /**
   * @brief Returns the number of neighbors of a vertex in the graph.
   * @param vertex The vertex.
   * @return The number of neighbors.
   */
  SYCL_EXTERNAL inline size_t getDegree(vertex_t vertex) const { return _row_offsets[vertex + 1] - _row_offsets[vertex]; }

  /**
   * @brief Returns the edge id of the first out-edge of a vertex, i.e. its row offset.
   * @param vertex The vertex.
   * @return The id of the first out-edge; the out-edges are `[getFirstEdge(v), getFirstEdge(v) + getDegree(v))`.
   * @note Renamed from `getFirstNeighbor()` (which was declared to return a `vertex_t`) after 2026.1.0.
   */
  SYCL_EXTERNAL inline edge_t getFirstEdge(vertex_t vertex) const { return _row_offsets[vertex]; }

  /// @brief Returns the device pointer to the column indices (edge destinations).
  SYCL_EXTERNAL IndexT* getColumnIndices() const { return _column_indices; }

  /// @brief Returns the device pointer to the row offsets.
  SYCL_EXTERNAL OffsetT* getRowOffsets() const { return _row_offsets; }

  /// @brief Returns the device pointer to the edge weights.
  SYCL_EXTERNAL ValueT* getValues() const { return _nnz_values; }

  /// @brief Returns the source vertex of an edge, found by binary search over the row offsets.
  /// @return The source vertex, or getVertexCount() if `edge` is out of range.
  SYCL_EXTERNAL vertex_t getSourceVertex(edge_t edge) const {
    // binary search
    vertex_t low = 0;
    vertex_t high = _n_rows - 1;
    while (low <= high) {
      vertex_t mid = low + (high - low) / 2;
      if (_row_offsets[mid] <= edge && edge < _row_offsets[mid + 1]) {
        return mid;
      } else if (_row_offsets[mid] > edge) {
        high = mid - 1;
      } else {
        low = mid + 1;
      }
    }
    return _n_rows;
  }

  /// @brief Returns the destination vertex of an edge.
  SYCL_EXTERNAL vertex_t getDestinationVertex(edge_t edge) const { return _column_indices[edge]; }

  /// @brief Returns the weight of an edge.
  SYCL_EXTERNAL weight_t getEdgeWeight(edge_t edge) const { return _nnz_values[edge]; }

  /// @brief Returns an iterator to the first neighbour of a vertex.
  SYCL_EXTERNAL inline GraphCSRDevice::NeighborIterator begin(vertex_t vertex) const {
    return NeighborIterator(_column_indices, _column_indices + _row_offsets[vertex]);
  }

  /// @brief Returns an iterator past the last neighbour of a vertex.
  SYCL_EXTERNAL inline GraphCSRDevice::NeighborIterator end(vertex_t vertex) const {
    return NeighborIterator(_column_indices, _column_indices + _row_offsets[vertex + 1]);
  }

  /**
   * @brief Counts the common neighbours of two vertices by merging their adjacency lists.
   *
   * The adjacency lists must be sorted by vertex id, as the readers produce them.
   *
   * @param src The first vertex.
   * @param dst The second vertex.
   * @param func Called with each common neighbour.
   * @return The number of common neighbours.
   */
  template<typename Func>
  SYCL_EXTERNAL inline size_t getIntersectionCount(const vertex_t& src, const vertex_t& dst, Func&& func) const {
    size_t count = 0;

    size_t degree_src = getDegree(src);
    size_t degree_dst = getDegree(dst);

    if (degree_src == 0 || degree_dst == 0) { return 0; }

    auto it_src = begin(src);
    auto it_dst = begin(dst);
    auto end_src = end(src);
    auto end_dst = end(dst);
    while (it_src != end_src && it_dst != end_dst) {
      if (*it_src == *it_dst) {
        func(*it_src);
        ++it_src;
        ++it_dst;
        ++count;
      } else if (*it_src < *it_dst) {
        ++it_src;
      } else {
        ++it_dst;
      }
    }
    return count;
  }

  IndexT _n_rows;      ///< The number of rows in the graph.
  OffsetT _n_nonzeros; ///< The number of non-zero values in the graph.

  IndexT* _column_indices; ///< Pointer to the column indices of the graph.
  OffsetT* _row_offsets;   ///< Pointer to the row offsets of the graph.
  ValueT* _nnz_values;     ///< Pointer to the non-zero values of the graph.
};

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
      : Graph<IndexT, OffsetT, ValueT>(properties), _queue(q), _csr(csr), _owns_inverse_graph(properties.directed) {
    initializeGraphStorage(_csr, properties);
  }

  /// @brief As the copying constructor, but takes ownership of the host CSR.
  GraphCSR(sycl::queue& q, formats::CSR<ValueT, IndexT, OffsetT>&& csr, Properties properties)
      : Graph<IndexT, OffsetT, ValueT>(properties), _queue(q), _csr(std::move(csr)), _owns_inverse_graph(properties.directed) {
    initializeGraphStorage(_csr, properties);
  }

  GraphCSR(const GraphCSR&) = delete;
  GraphCSR& operator=(const GraphCSR&) = delete;

  GraphCSR(GraphCSR&& other) noexcept
      : Graph<IndexT, OffsetT, ValueT>(other.getProperties()), _queue(other._queue), _csr(std::move(other._csr)), _device_graph(other._device_graph),
        _inverse_device_graph(other._inverse_device_graph), _owns_inverse_graph(other._owns_inverse_graph) {
    other._device_graph = {};
    other._inverse_device_graph = {};
    other._owns_inverse_graph = false;
  }

  GraphCSR& operator=(GraphCSR&&) = delete;

  /**
   * @brief Frees the graph's USM memory.
   */
  ~GraphCSR() {
    releaseGraphStorage(_device_graph);

    if (_owns_inverse_graph) {
      releaseGraphStorage(_inverse_device_graph);
    } else {
      _inverse_device_graph = {};
    }
  }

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
  void initializeGraphStorage(const formats::CSR<ValueT, IndexT, OffsetT>& csr, const Properties& properties) {
    IndexT n_rows = csr.getRowOffsetsSize();
    OffsetT n_nonzeros = csr.getNumNonzeros();
    OffsetT* row_offsets = memory::detail::memoryAlloc<OffsetT, Space>(n_rows + 1, _queue);
    IndexT* column_indices = memory::detail::memoryAlloc<IndexT, Space>(n_nonzeros, _queue);
    ValueT* nnz_values = memory::detail::memoryAlloc<ValueT, Space>(n_nonzeros, _queue);

    auto e1 = _queue.copy(csr.getRowOffsets().data(), row_offsets, n_rows + 1);
    auto e2 = _queue.copy(csr.getColumnIndices().data(), column_indices, n_nonzeros);
    auto e3 = _queue.copy(csr.getValues().data(), nnz_values, n_nonzeros);
    e1.wait();
    e2.wait();
    e3.wait();

    this->_device_graph = {n_rows, n_nonzeros, column_indices, row_offsets, nnz_values};

    if (properties.directed) {
      formats::CSR<ValueT, IndexT, OffsetT> inverted_csr = csr.invert();

      OffsetT* inv_row_offsets = memory::detail::memoryAlloc<OffsetT, Space>(n_rows + 1, _queue);
      IndexT* inv_column_indices = memory::detail::memoryAlloc<IndexT, Space>(n_nonzeros, _queue);
      ValueT* inv_nnz_values = memory::detail::memoryAlloc<ValueT, Space>(n_nonzeros, _queue);
      auto e4 = _queue.copy(inverted_csr.getRowOffsets().data(), inv_row_offsets, n_rows + 1);
      auto e5 = _queue.copy(inverted_csr.getColumnIndices().data(), inv_column_indices, n_nonzeros);
      auto e6 = _queue.copy(inverted_csr.getValues().data(), inv_nnz_values, n_nonzeros);
      e4.wait();
      e5.wait();
      e6.wait();
      this->_inverse_device_graph = {n_rows, n_nonzeros, inv_column_indices, inv_row_offsets, inv_nnz_values};
    } else {
      this->_inverse_device_graph = this->_device_graph;
    }
  }

  void releaseGraphStorage(GraphCSRDevice<IndexT, OffsetT, ValueT>& graph) {
    memory::detail::releaseUSM(graph._row_offsets, _queue);
    memory::detail::releaseUSM(graph._column_indices, _queue);
    memory::detail::releaseUSM(graph._nnz_values, _queue);
  }

  sycl::queue& _queue; ///< The SYCL queue associated with the graph.
  formats::CSR<ValueT, IndexT, OffsetT> _csr;
  GraphCSRDevice<IndexT, OffsetT, ValueT> _device_graph{};
  GraphCSRDevice<IndexT, OffsetT, ValueT> _inverse_device_graph{};
  bool _owns_inverse_graph = false;
};
} // namespace detail
} // namespace graph
} // namespace sygraph
