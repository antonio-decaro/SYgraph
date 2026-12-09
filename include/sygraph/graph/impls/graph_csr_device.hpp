/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>

#include <sycl/sycl.hpp>

namespace sygraph {
namespace graph {
namespace detail {

/**
 * @brief Device view of a CSR matrix, returned by GraphCSR::getDeviceGraph() / getInverseDeviceGraph() and by
 * CSRStorage::view(). Rows may differ from columns (for instance in a hypergraph side view).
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

} // namespace detail
} // namespace graph
} // namespace sygraph
