/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <utility>

#include <sycl/sycl.hpp>

#include <sygraph/formats/csr.hpp>
#include <sygraph/graph/impls/graph_csr_device.hpp>
#include <sygraph/utils/memory.hpp>

namespace sygraph {
namespace graph {
namespace detail {

/**
 * @brief Owns the USM copy of one CSR matrix and hands out its device view.
 *
 * The matrix may be rectangular: the view's `getVertexCount()` is the number of rows, and column indices may range
 * over a different set (for instance hyperedges, for a hypergraph incidence matrix). Shared by GraphCSR, which owns one
 * (undirected) or two (directed) of them, and by graph::detail::HypergraphCSR, which owns two (the CSR and the CSC of H).
 *
 * Move-only. The arrays are freed when the storage is destroyed, so views taken from it must not outlive it.
 *
 * @tparam Space The memory space of the arrays.
 * @tparam IndexT The type of the column indices.
 * @tparam OffsetT The type of the row offsets.
 * @tparam ValueT The type of the stored values.
 */
template<memory::space Space, typename IndexT, typename OffsetT, typename ValueT>
class CSRStorage {
public:
  using view_t = GraphCSRDevice<IndexT, OffsetT, ValueT>; ///< The device view type.

  /// @brief An empty storage, owning nothing.
  CSRStorage() = default;

  /// @brief Copies `csr` into newly allocated USM arrays in `Space`.
  CSRStorage(sycl::queue& q, const formats::CSR<ValueT, IndexT, OffsetT>& csr) : _queue(&q) {
    IndexT n_rows = csr.getRowOffsetsSize();
    OffsetT n_nonzeros = csr.getNumNonzeros();
    OffsetT* row_offsets = memory::detail::memoryAlloc<OffsetT, Space>(n_rows + 1, q);
    IndexT* column_indices = memory::detail::memoryAlloc<IndexT, Space>(n_nonzeros, q);
    ValueT* nnz_values = memory::detail::memoryAlloc<ValueT, Space>(n_nonzeros, q);

    auto e1 = q.copy(csr.getRowOffsets().data(), row_offsets, n_rows + 1);
    auto e2 = q.copy(csr.getColumnIndices().data(), column_indices, n_nonzeros);
    auto e3 = q.copy(csr.getValues().data(), nnz_values, n_nonzeros);
    e1.wait();
    e2.wait();
    e3.wait();

    _view = {n_rows, n_nonzeros, column_indices, row_offsets, nnz_values};
  }

  CSRStorage(const CSRStorage&) = delete;
  CSRStorage& operator=(const CSRStorage&) = delete;

  CSRStorage(CSRStorage&& other) noexcept : _queue(other._queue), _view(other._view) {
    other._queue = nullptr;
    other._view = {};
  }

  CSRStorage& operator=(CSRStorage&& other) noexcept {
    if (this != &other) {
      release();
      _queue = other._queue;
      _view = other._view;
      other._queue = nullptr;
      other._view = {};
    }
    return *this;
  }

  ~CSRStorage() { release(); }

  /// @brief Returns the device view. Valid while this storage is alive.
  const view_t& view() const { return _view; }

  /// @brief Returns whether the storage owns no arrays.
  bool empty() const { return _queue == nullptr; }

private:
  void release() {
    if (_queue == nullptr) { return; }
    memory::detail::releaseUSM(_view._row_offsets, *_queue);
    memory::detail::releaseUSM(_view._column_indices, *_queue);
    memory::detail::releaseUSM(_view._nnz_values, *_queue);
    _view = {};
    _queue = nullptr;
  }

  sycl::queue* _queue = nullptr;
  view_t _view{};
};

} // namespace detail
} // namespace graph
} // namespace sygraph
