/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <memory>
#include <sycl/sycl.hpp>
#include <stdexcept>
#include <vector>

#include <sygraph/utils/memory.hpp>
#include <sygraph/utils/types.hpp>

namespace sygraph {
namespace formats {


/**
 * @class CSR
 * @brief Compressed Sparse Row (CSR) matrix format.
 *
 * This class represents a sparse matrix in CSR format, on the host. It is the input of graph::build::fromCSR(): row
 * `v` holds the out-edges of vertex `v`.
 *
 * @tparam ValueT Type of the non-zero values in the matrix (edge weights).
 * @tparam IndexT Type of the indices (default is types::index_t).
 * @tparam OffsetT Type of the offsets (default is types::offset_t). To build a device graph, use the same type as
 * `IndexT`.
 *
 * The CSR format stores the matrix in three separate arrays:
 * - row offsets: array of size (n_rows + 1); the entries of row `v` are at positions `[row_offsets[v], row_offsets[v+1])`
 *   of the other two arrays;
 * - column indices: the column (destination vertex) of each non-zero value;
 * - values: the non-zero values (edge weights).
 */
template<typename ValueT, typename IndexT = types::index_t, typename OffsetT = types::offset_t>
class CSR {
public:
  using value_t = ValueT;   ///< Type of the non-zero values (edge weights).
  using index_t = IndexT;   ///< Type of the column indices (vertex ids).
  using offset_t = OffsetT; ///< Type of the row offsets (edge ids).

  /**
   * @brief Default constructor.
   *
   * Creates an empty CSR matrix.
   */
  CSR() = default;


  /**
   * @brief Constructs a CSR (Compressed Sparse Row) matrix.
   *
   * @param row_offsets A vector containing the row offsets.
   * @param column_indices A vector containing the column indices.
   * @param nnz_values A vector containing the non-zero values.
   */
  CSR(std::vector<OffsetT> row_offsets, std::vector<IndexT> column_indices, std::vector<ValueT> nnz_values)
      : _row_offsets(row_offsets), _column_indices(column_indices), _nnz_values(nnz_values) {}

  /**
   * @brief Constructor for the CSR (Compressed Sparse Row) class.
   *
   * This constructor initializes the CSR matrix with the given number of rows and non-zero elements.
   * It resizes the internal vectors to accommodate the specified number of rows and non-zero values.
   *
   * @param n_rows The number of rows in the matrix.
   * @param n_nonzeros The number of non-zero elements in the matrix.
   */
  CSR(IndexT n_rows, OffsetT n_nonzeros) {
    _row_offsets.resize(n_rows + 1);
    _column_indices.resize(n_nonzeros);
    _nnz_values.resize(n_nonzeros);
  }

  /**
   * @brief Default destructor for the CSR class.
   */
  ~CSR() = default;

  // Getters
  /**
   * @brief Returns the number of rows (vertices).
   *
   * The row offsets array has one more element than the number of rows.
   *
   * @return IndexT The size of the row offsets array minus one.
   */
  IndexT getRowOffsetsSize() const { return _row_offsets.size() - 1; }

  /**
   * @brief Returns the number of non-zero elements in the CSR (Compressed Sparse Row) matrix.
   *
   * This function calculates the number of non-zero elements by returning the size of the
   * column_indices vector, which stores the column indices of the non-zero elements.
   *
   * @return OffsetT The number of non-zero elements in the CSR matrix.
   */
  OffsetT getNumNonzeros() const { return _column_indices.size(); }

  /**
   * @brief Retrieves the row offsets of the CSR (Compressed Sparse Row) format.
   *
   * This function returns a constant reference to the vector containing the row offsets.
   * The row offsets vector indicates the starting index of each row in the values array.
   *
   * @return const std::vector<OffsetT>& A constant reference to the vector of row offsets.
   */
  const std::vector<OffsetT>& getRowOffsets() const { return _row_offsets; }

  /**
   * @brief Retrieves the row offsets of the CSR (Compressed Sparse Row) format.
   *
   * This function returns a reference to the vector containing the row offsets.
   * The row offsets vector indicates the starting index of each row in the values array.
   *
   * @return std::vector<OffsetT>& A reference to the vector of row offsets.
   */
  std::vector<OffsetT>& getRowOffsets() { return _row_offsets; }

  /**
   * @brief Retrieves the column indices of the CSR (Compressed Sparse Row) format.
   *
   * @return A constant reference to a vector containing the column indices.
   */
  const std::vector<IndexT>& getColumnIndices() const { return _column_indices; }

  /**
   * @brief Retrieves the column indices of the CSR (Compressed Sparse Row) format.
   *
   * @return A reference to a vector containing the column indices.
   */
  std::vector<IndexT>& getColumnIndices() { return _column_indices; }

  /**
   * @brief Retrieves the non-zero values of the CSR (Compressed Sparse Row) format.
   *
   * @return A constant reference to a vector containing the non-zero values.
   */
  const std::vector<ValueT>& getValues() const { return _nnz_values; }

  /**
   * @brief Retrieves the non-zero values of the CSR (Compressed Sparse Row) format.
   *
   * @return A reference to a vector containing the non-zero values.
   */
  std::vector<ValueT>& getValues() { return _nnz_values; }

  // Setters

  /**
   * @brief Sets the row offsets of the CSR (Compressed Sparse Row) format.
   *
   * This function sets the row offsets of the CSR matrix to the specified vector of offsets.
   *
   * @param offsets A vector containing the row offsets.
   */
  void setRowOffsets(const std::vector<OffsetT>& offsets) { _row_offsets = offsets; }

  /**
   * @brief Sets the column indices of the CSR (Compressed Sparse Row) format.
   *
   * This function sets the column indices of the CSR matrix to the specified vector of indices.
   *
   * @param indices A vector containing the column indices.
   */
  void setColumnIndices(const std::vector<IndexT>& indices) { _column_indices = indices; }

  /**
   * @brief Sets the non-zero values of the CSR (Compressed Sparse Row) format.
   *
   * This function sets the non-zero values of the CSR matrix to the specified vector of values.
   *
   * @param values A vector containing the non-zero values.
   */
  void setNnzValues(const std::vector<ValueT>& values) { _nnz_values = values; }

  /**
   * @brief Returns the transpose (inverse adjacency) of the current CSR matrix.
   *
   * This method constructs a new CSR where rows and columns are swapped. It is mainly used to build
   * the incoming-edge structure of a directed graph starting from its outgoing adjacency. The matrix is
   * assumed square; use invert(n_cols) for a rectangular matrix.
   *
   * @return CSR<ValueT, IndexT, OffsetT> The transposed CSR matrix.
   */
  CSR<ValueT, IndexT, OffsetT> invert() const { return invert(getRowOffsetsSize()); }

  /**
   * @brief Returns the transpose of a matrix with `n_cols` columns, which may differ from the number of rows.
   *
   * The result has `n_cols` rows. Its rows list the original row indices in increasing order, so the transpose
   * of a CSR is sorted even when the original rows are not. For a hypergraph incidence matrix (vertices as rows,
   * hyperedges as columns) the result is the CSC of the matrix, read as a CSR over hyperedges.
   *
   * @param n_cols The number of columns of this matrix.
   * @return CSR<ValueT, IndexT, OffsetT> The transposed CSR matrix, with `n_cols` rows.
   * @throws std::out_of_range if a column index is not below `n_cols`.
   */
  CSR<ValueT, IndexT, OffsetT> invert(IndexT n_cols) const {
    IndexT n_rows = getRowOffsetsSize();
    OffsetT n_nonzeros = getNumNonzeros();

    std::vector<OffsetT> inv_row_offsets(static_cast<size_t>(n_cols) + 1, 0);
    std::vector<IndexT> inv_column_indices(n_nonzeros);
    std::vector<ValueT> inv_values(n_nonzeros);

    // Count the entries of each column to build the row offsets of the transpose
    for (OffsetT idx = 0; idx < n_nonzeros; ++idx) {
      IndexT column = _column_indices[idx];
      if (column >= n_cols) { throw std::out_of_range("CSR::invert: column index out of range"); }
      inv_row_offsets[static_cast<size_t>(column) + 1]++;
    }

    for (IndexT col = 0; col < n_cols; ++col) { inv_row_offsets[col + 1] += inv_row_offsets[col]; }

    // Insert (col -> row) entries using the computed offsets
    std::vector<OffsetT> write_offsets = inv_row_offsets;
    for (IndexT row = 0; row < n_rows; ++row) {
      OffsetT row_start = _row_offsets[row];
      OffsetT row_end = _row_offsets[row + 1];
      for (OffsetT idx = row_start; idx < row_end; ++idx) {
        IndexT column = _column_indices[idx];
        OffsetT dest = write_offsets[column]++;
        inv_column_indices[dest] = row;
        inv_values[dest] = _nnz_values[idx];
      }
    }

    return CSR<ValueT, IndexT, OffsetT>(std::move(inv_row_offsets), std::move(inv_column_indices), std::move(inv_values));
  }

private:
  std::vector<OffsetT> _row_offsets;
  std::vector<IndexT> _column_indices;
  std::vector<ValueT> _nnz_values;
};

} // namespace formats
} // namespace sygraph
