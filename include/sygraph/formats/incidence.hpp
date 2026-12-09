/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <sygraph/formats/csr.hpp>
#include <sygraph/graph/properties.hpp>

namespace sygraph {
namespace formats {

/**
 * @brief Host description of a hypergraph: its incidence matrix H plus optional hyperedge weights.
 *
 * H has one row per vertex and one column per hyperedge; row v lists the hyperedges that contain v, sorted. The CSR
 * values are the pin weights (1 when the hypergraph has none). This is what the readers in io/read_incidence.hpp produce
 * and what build::fromIncidence() consumes.
 *
 * @tparam ValueT The type of the weights.
 * @tparam IndexT The type of vertex and hyperedge ids.
 * @tparam OffsetT The type of pin ids (row offsets).
 */
template<typename ValueT, typename IndexT, typename OffsetT>
struct Incidence {
  formats::CSR<ValueT, IndexT, OffsetT> pins; ///< H as CSR: vertices are rows, hyperedges are columns.
  IndexT n_hyperedges = 0;                    ///< Number of columns of H.
  std::vector<ValueT> hyperedge_weights;      ///< Empty, or one weight per hyperedge.
  graph::HypergraphProperties properties;                      ///< Which weights are meaningful.
};

/**
 * @brief Builds an Incidence from a list of pins `(vertex, hyperedge, weight)`.
 *
 * Pins may come in any order. A pin listed more than once is kept once, with the weight of its first occurrence: a
 * hyperedge is a set of vertices.
 *
 * @param n_vertices Number of vertices (rows of H).
 * @param n_hyperedges Number of hyperedges (columns of H).
 * @param pins The pins; ids are 0-based.
 * @param properties Stored as is in the result.
 * @param hyperedge_weights Empty, or one weight per hyperedge.
 * @throws std::runtime_error if a pin is out of range or the weight vector has the wrong size.
 */
template<typename ValueT, typename IndexT, typename OffsetT>
Incidence<ValueT, IndexT, OffsetT> fromPins(size_t n_vertices,
                                            size_t n_hyperedges,
                                            std::vector<std::tuple<IndexT, IndexT, ValueT>> pins,
                                            graph::HypergraphProperties properties = {},
                                            std::vector<ValueT> hyperedge_weights = {}) {
  if (!hyperedge_weights.empty() && hyperedge_weights.size() != n_hyperedges) {
    throw std::runtime_error("Expected " + std::to_string(n_hyperedges) + " hyperedge weights, got " + std::to_string(hyperedge_weights.size()));
  }
  for (const auto& [v, e, w] : pins) {
    if (static_cast<size_t>(v) >= n_vertices || static_cast<size_t>(e) >= n_hyperedges) {
      throw std::runtime_error("Pin (" + std::to_string(v) + ", " + std::to_string(e) + ") out of range for " + std::to_string(n_vertices)
                               + " vertices and " + std::to_string(n_hyperedges) + " hyperedges");
    }
  }

  std::stable_sort(pins.begin(), pins.end(), [](const auto& a, const auto& b) {
    return std::get<0>(a) < std::get<0>(b) || (std::get<0>(a) == std::get<0>(b) && std::get<1>(a) < std::get<1>(b));
  });
  pins.erase(std::unique(pins.begin(),
                         pins.end(),
                         [](const auto& a, const auto& b) { return std::get<0>(a) == std::get<0>(b) && std::get<1>(a) == std::get<1>(b); }),
             pins.end());

  std::vector<OffsetT> offsets(n_vertices + 1, 0);
  std::vector<IndexT> columns;
  std::vector<ValueT> values;
  columns.reserve(pins.size());
  values.reserve(pins.size());
  for (const auto& [v, e, w] : pins) {
    offsets[static_cast<size_t>(v) + 1]++;
    columns.push_back(e);
    values.push_back(w);
  }
  for (size_t i = 0; i < n_vertices; ++i) { offsets[i + 1] += offsets[i]; }

  Incidence<ValueT, IndexT, OffsetT> result;
  result.pins = formats::CSR<ValueT, IndexT, OffsetT>(std::move(offsets), std::move(columns), std::move(values));
  result.n_hyperedges = static_cast<IndexT>(n_hyperedges);
  result.hyperedge_weights = std::move(hyperedge_weights);
  result.properties = properties;
  result.properties.weighted_hyperedges = properties.weighted_hyperedges || !result.hyperedge_weights.empty();
  return result;
}

} // namespace formats
} // namespace sygraph
