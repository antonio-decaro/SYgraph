/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <fstream>
#include <istream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <sygraph/formats/incidence.hpp>
#include <sygraph/graph/properties.hpp>
#include <sygraph/io/read_csr.hpp>

namespace sygraph {
namespace io {
/**
 * @brief Readers that produce a hypergraph Incidence.
 *
 * Three formats give the same result for the same hypergraph:
 * - fromHgr(): the hMETIS / PaToH `.hgr` text format;
 * - fromPinList(): a COO list of pins;
 * - fromMM(): a rectangular MatrixMarket matrix (rows are vertices, columns are hyperedges).
 */
namespace incidence {
namespace detail {

inline bool skippable(const std::string& line) { return line.find_first_not_of(" \t\r") == std::string::npos || line[0] == '%'; }

inline bool nextLine(std::istream& iss, std::string& line) {
  while (std::getline(iss, line)) {
    if (!skippable(line)) { return true; }
  }
  return false;
}

} // namespace detail

/**
 * @brief Reads a hypergraph in hMETIS `.hgr` format.
 *
 * The header is `m n [fmt]`: m hyperedges, n vertices, and an optional format code (`1`: hyperedge weights, `10`: vertex
 * weights, `11`: both). Then one line per hyperedge: `[weight] v1 v2 ...`, with 1-based vertex ids. Vertex weights,
 * when present, follow as n lines and are skipped (SYgraph stores no vertex weights). `%` lines are comments. Pins are
 * unweighted (value 1).
 *
 * @throws std::runtime_error on a malformed header or line, an id out of range, or missing lines.
 */
template<typename ValueT, typename IndexT, typename OffsetT>
formats::Incidence<ValueT, IndexT, OffsetT> fromHgr(std::istream& iss) {
  std::string line;
  if (!detail::nextLine(iss, line)) { throw std::runtime_error("hgr: missing header"); }
  size_t m = 0, n = 0, fmt = 0;
  {
    std::istringstream h{line};
    if (!(h >> m >> n)) { throw std::runtime_error("hgr: malformed header \"" + line + "\""); }
    if (!(h >> fmt)) { fmt = 0; }
    if (fmt != 0 && fmt != 1 && fmt != 10 && fmt != 11) { throw std::runtime_error("hgr: unsupported format code " + std::to_string(fmt)); }
  }
  const bool edge_weights = (fmt % 10) == 1;
  const bool vertex_weights = fmt >= 10;

  std::vector<std::tuple<IndexT, IndexT, ValueT>> pins;
  std::vector<ValueT> weights;
  if (edge_weights) { weights.reserve(m); }
  for (size_t e = 0; e < m; ++e) {
    if (!detail::nextLine(iss, line)) { throw std::runtime_error("hgr: expected " + std::to_string(m) + " hyperedge lines"); }
    std::istringstream l{line};
    if (edge_weights) {
      ValueT w;
      if (!(l >> w)) { throw std::runtime_error("hgr: missing hyperedge weight in \"" + line + "\""); }
      weights.push_back(w);
    }
    size_t v;
    while (l >> v) {
      if (v < 1 || v > n) { throw std::runtime_error("hgr: vertex " + std::to_string(v) + " out of range in \"" + line + "\""); }
      pins.emplace_back(static_cast<IndexT>(v - 1), static_cast<IndexT>(e), static_cast<ValueT>(1));
    }
    if (!l.eof()) { throw std::runtime_error("hgr: malformed hyperedge line \"" + line + "\""); }
  }
  if (vertex_weights) {
    for (size_t v = 0; v < n; ++v) {
      if (!detail::nextLine(iss, line)) { throw std::runtime_error("hgr: expected " + std::to_string(n) + " vertex weight lines"); }
    }
  }

  graph::HypergraphProperties props;
  props.weighted_hyperedges = edge_weights;
  return formats::fromPins<ValueT, IndexT, OffsetT>(n, m, std::move(pins), props, std::move(weights));
}

/**
 * @brief Reads a hypergraph as a COO list of pins.
 *
 * The header is `n m p` (vertices, hyperedges, pins), followed by p lines `v e [w]` with 0-based ids and an optional
 * pin weight (1 when omitted). `%` lines are comments.
 *
 * @throws std::runtime_error on a malformed header or line, an id out of range, or a pin count that differs from p.
 */
template<typename ValueT, typename IndexT, typename OffsetT>
formats::Incidence<ValueT, IndexT, OffsetT> fromPinList(std::istream& iss) {
  std::string line;
  if (!detail::nextLine(iss, line)) { throw std::runtime_error("pin list: missing header"); }
  size_t n = 0, m = 0, p = 0;
  if (!(std::istringstream{line} >> n >> m >> p)) { throw std::runtime_error("pin list: malformed header \"" + line + "\""); }

  std::vector<std::tuple<IndexT, IndexT, ValueT>> pins;
  pins.reserve(p);
  bool weighted = false;
  while (detail::nextLine(iss, line)) {
    std::istringstream l{line};
    size_t v, e;
    ValueT w = static_cast<ValueT>(1);
    if (!(l >> v >> e)) { throw std::runtime_error("pin list: malformed pin \"" + line + "\""); }
    if (l >> w) {
      weighted = true;
    } else if (!l.eof()) {
      throw std::runtime_error("pin list: malformed pin \"" + line + "\"");
    }
    if (v >= n || e >= m) { throw std::runtime_error("pin list: pin out of range \"" + line + "\""); }
    pins.emplace_back(static_cast<IndexT>(v), static_cast<IndexT>(e), w);
  }
  if (pins.size() != p) { throw std::runtime_error("pin list: has " + std::to_string(pins.size()) + " pins, expected " + std::to_string(p)); }

  graph::HypergraphProperties props;
  props.weighted_pins = weighted;
  return formats::fromPins<ValueT, IndexT, OffsetT>(n, m, std::move(pins), props);
}

/**
 * @brief Reads a hypergraph as a rectangular MatrixMarket matrix: rows are vertices, columns are hyperedges.
 *
 * Pins are weighted unless the matrix is `pattern`. A `symmetric` matrix is read as a square incidence matrix.
 */
template<typename ValueT, typename IndexT, typename OffsetT>
formats::Incidence<ValueT, IndexT, OffsetT> fromMM(std::istream& iss) {
  graph::Properties gp;
  size_t cols = 0;
  formats::Incidence<ValueT, IndexT, OffsetT> result;
  result.pins = sygraph::io::csr::fromMM<ValueT, IndexT, OffsetT>(iss, &gp, &cols);
  result.n_hyperedges = static_cast<IndexT>(cols);
  result.properties.weighted_pins = gp.weighted;
  return result;
}

/// @brief Opens `filename` and calls the stream reader chosen by its extension: `.hgr`, `.mtx`, or a pin list otherwise.
template<typename ValueT, typename IndexT, typename OffsetT>
formats::Incidence<ValueT, IndexT, OffsetT> fromFile(const std::string& filename) {
  std::ifstream file(filename);
  if (!file.is_open()) { throw std::runtime_error("Failed to open file: " + filename); }
  auto ends_with = [&](const std::string& ext) {
    return filename.size() >= ext.size() && filename.compare(filename.size() - ext.size(), ext.size(), ext) == 0;
  };
  if (ends_with(".hgr")) { return fromHgr<ValueT, IndexT, OffsetT>(file); }
  if (ends_with(".mtx")) { return fromMM<ValueT, IndexT, OffsetT>(file); }
  return fromPinList<ValueT, IndexT, OffsetT>(file);
}

} // namespace incidence
} // namespace io
} // namespace sygraph
