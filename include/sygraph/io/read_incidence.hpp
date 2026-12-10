/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <istream>
#include <ostream>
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
 * @brief Readers and writers that produce or consume a formats::Incidence, as io::csr does for formats::CSR.
 *
 * - fromCOO(): a COO list of pins (the default text format, like io::coo::fromCOO for graphs);
 * - fromMM(): a rectangular MatrixMarket matrix (rows are vertices, columns are hyperedges);
 * - fromHgr(): the hMETIS / PaToH `.hgr` text format;
 * - toBinary() / fromBinary(): SYgraph's binary format, for fast reloading.
 *
 * The caller picks the reader, as with graphs. Every text reader goes through formats::fromPins(), so the result is
 * sorted and free of duplicate pins whatever the format. Properties are reported through an optional out-parameter
 * and passed to graph::build::fromIncidence(), as with io::csr and graph::build::fromCSR().
 */
namespace incidence {
namespace detail {
namespace binary {
static constexpr uint64_t magic = 0x5359474848475201ULL; // "SYGHHGR" + version marker
static constexpr uint8_t weighted_pins_mask = 0x1;
static constexpr uint8_t weighted_hyperedges_mask = 0x2;
} // namespace binary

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
 * @param iss The input stream.
 * @param properties If not null, receives the properties of the hypergraph read.
 * @throws std::runtime_error on a malformed header or line, an id out of range, or missing lines.
 */
template<typename ValueT, typename IndexT, typename OffsetT>
formats::Incidence<ValueT, IndexT, OffsetT> fromHgr(std::istream& iss, graph::HypergraphProperties* properties = nullptr) {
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

  if (properties) { *properties = {.weighted_pins = false, .weighted_hyperedges = edge_weights}; }
  return formats::fromPins<ValueT, IndexT, OffsetT>(n, m, std::move(pins), std::move(weights));
}

/**
 * @brief Reads a hypergraph as a COO list of pins.
 *
 * The header is `n m p` (vertices, hyperedges, pins), followed by p lines `v e [w]` with 0-based ids and an optional
 * pin weight (1 when omitted). `%` lines are comments.
 *
 * @param iss The input stream.
 * @param properties If not null, receives the properties of the hypergraph read.
 * @throws std::runtime_error on a malformed header or line, an id out of range, or a pin count that differs from p.
 */
template<typename ValueT, typename IndexT, typename OffsetT>
formats::Incidence<ValueT, IndexT, OffsetT> fromCOO(std::istream& iss, graph::HypergraphProperties* properties = nullptr) {
  std::string line;
  if (!detail::nextLine(iss, line)) { throw std::runtime_error("COO: missing header"); }
  size_t n = 0, m = 0, p = 0;
  if (!(std::istringstream{line} >> n >> m >> p)) { throw std::runtime_error("COO: malformed header \"" + line + "\""); }

  std::vector<std::tuple<IndexT, IndexT, ValueT>> pins;
  pins.reserve(p);
  bool weighted = false;
  while (detail::nextLine(iss, line)) {
    std::istringstream l{line};
    size_t v, e;
    ValueT w = static_cast<ValueT>(1);
    if (!(l >> v >> e)) { throw std::runtime_error("COO: malformed pin \"" + line + "\""); }
    if (l >> w) {
      weighted = true;
    } else if (!l.eof()) {
      throw std::runtime_error("COO: malformed pin \"" + line + "\"");
    }
    if (v >= n || e >= m) { throw std::runtime_error("COO: pin out of range \"" + line + "\""); }
    pins.emplace_back(static_cast<IndexT>(v), static_cast<IndexT>(e), w);
  }
  if (pins.size() != p) { throw std::runtime_error("COO: has " + std::to_string(pins.size()) + " pins, expected " + std::to_string(p)); }

  if (properties) { *properties = {.weighted_pins = weighted, .weighted_hyperedges = false}; }
  return formats::fromPins<ValueT, IndexT, OffsetT>(n, m, std::move(pins));
}

/**
 * @brief Reads a hypergraph as a rectangular MatrixMarket matrix: rows are vertices, columns are hyperedges.
 *
 * The entries go through formats::fromPins(), so duplicate entries are kept once, as with the other readers. Pins are
 * weighted unless the matrix is `pattern`. A `symmetric` matrix must be square and is read with both triangles.
 *
 * @param iss The input stream.
 * @param properties If not null, receives the properties of the hypergraph read.
 * @throws std::runtime_error on a malformed file.
 */
template<typename ValueT, typename IndexT, typename OffsetT>
formats::Incidence<ValueT, IndexT, OffsetT> fromMM(std::istream& iss, graph::HypergraphProperties* properties = nullptr) {
  graph::Properties gp;
  size_t n_hyperedges = 0;
  auto csr = sygraph::io::csr::fromMM<ValueT, IndexT, OffsetT>(iss, &gp, &n_hyperedges);
  const size_t n_vertices = csr.getRowOffsetsSize();

  std::vector<std::tuple<IndexT, IndexT, ValueT>> pins;
  pins.reserve(csr.getNumNonzeros());
  for (size_t v = 0; v < n_vertices; ++v) {
    for (OffsetT i = csr.getRowOffsets()[v]; i < csr.getRowOffsets()[v + 1]; ++i) {
      pins.emplace_back(static_cast<IndexT>(v), csr.getColumnIndices()[i], csr.getValues()[i]);
    }
  }
  if (properties) { *properties = {.weighted_pins = gp.weighted, .weighted_hyperedges = false}; }
  return formats::fromPins<ValueT, IndexT, OffsetT>(n_vertices, n_hyperedges, std::move(pins));
}

/**
 * @brief Opens `filename` and reads it with fromMM(std::istream&, graph::HypergraphProperties*).
 * @throws std::runtime_error if the file cannot be opened or is malformed.
 */
template<typename ValueT, typename IndexT, typename OffsetT>
formats::Incidence<ValueT, IndexT, OffsetT> fromMM(const std::string& filename, graph::HypergraphProperties* properties = nullptr) {
  std::ifstream file(filename);
  if (!file.is_open()) { throw std::runtime_error("Failed to open file: " + filename); }
  return fromMM<ValueT, IndexT, OffsetT>(file, properties);
}

/**
 * @brief Serializes an Incidence to a binary stream, read back by fromBinary().
 *
 * Layout: a 16-byte header (magic, version, property flags), then the vertex, hyperedge, pin and hyperedge-weight
 * counts as `size_t`, then the row offsets, column indices, pin values and hyperedge weights. The arrays are written
 * with the sizes of the template types: read the file back with the same types.
 *
 * @param incidence The incidence to write.
 * @param oss The output stream. Open it in binary mode.
 * @param properties Stored in the header, and returned by fromBinary().
 * @throws std::runtime_error If the output stream is not in a good state.
 */
template<typename ValueT, typename IndexT, typename OffsetT>
void toBinary(const formats::Incidence<ValueT, IndexT, OffsetT>& incidence,
              std::ostream& oss,
              const graph::HypergraphProperties& properties = graph::HypergraphProperties()) {
  if (!oss) { throw std::runtime_error("Failed to write binary incidence"); }
  const auto& offsets = incidence.pins.getRowOffsets();
  const auto& columns = incidence.pins.getColumnIndices();
  const auto& values = incidence.pins.getValues();
  const auto& weights = incidence.hyperedge_weights;

  uint64_t magic = detail::binary::magic;
  uint8_t version = 1;
  uint8_t flags = 0;
  if (properties.weighted_pins) { flags |= detail::binary::weighted_pins_mask; }
  if (properties.weighted_hyperedges) { flags |= detail::binary::weighted_hyperedges_mask; }
  uint16_t reserved16 = 0;
  uint32_t reserved32 = 0;
  size_t counts[4] = {offsets.size() - 1, static_cast<size_t>(incidence.n_hyperedges), columns.size(), weights.size()};

  oss.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
  oss.write(reinterpret_cast<const char*>(&version), sizeof(version));
  oss.write(reinterpret_cast<const char*>(&flags), sizeof(flags));
  oss.write(reinterpret_cast<const char*>(&reserved16), sizeof(reserved16));
  oss.write(reinterpret_cast<const char*>(&reserved32), sizeof(reserved32));
  oss.write(reinterpret_cast<const char*>(counts), sizeof(counts));
  oss.write(reinterpret_cast<const char*>(offsets.data()), offsets.size() * sizeof(OffsetT));
  oss.write(reinterpret_cast<const char*>(columns.data()), columns.size() * sizeof(IndexT));
  oss.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(ValueT));
  oss.write(reinterpret_cast<const char*>(weights.data()), weights.size() * sizeof(ValueT));
  if (!oss) { throw std::runtime_error("Failed to write binary incidence"); }
}

/**
 * @brief Reads an Incidence written by toBinary().
 *
 * @param iss The input stream. Open it in binary mode.
 * @param properties If not null, receives the properties stored in the header.
 * @throws std::runtime_error If the stream is not a binary incidence, ends early, or holds inconsistent offsets.
 */
template<typename ValueT, typename IndexT, typename OffsetT>
formats::Incidence<ValueT, IndexT, OffsetT> fromBinary(std::istream& iss, graph::HypergraphProperties* properties = nullptr) {
  uint64_t magic = 0;
  uint8_t version = 0;
  uint8_t flags = 0;
  uint16_t reserved16 = 0;
  uint32_t reserved32 = 0;
  size_t counts[4] = {0, 0, 0, 0};
  iss.read(reinterpret_cast<char*>(&magic), sizeof(magic));
  if (!iss || magic != detail::binary::magic) { throw std::runtime_error("Not a binary incidence file"); }
  iss.read(reinterpret_cast<char*>(&version), sizeof(version));
  iss.read(reinterpret_cast<char*>(&flags), sizeof(flags));
  iss.read(reinterpret_cast<char*>(&reserved16), sizeof(reserved16));
  iss.read(reinterpret_cast<char*>(&reserved32), sizeof(reserved32));
  iss.read(reinterpret_cast<char*>(counts), sizeof(counts));
  if (!iss) { throw std::runtime_error("Truncated binary incidence: incomplete header"); }
  const auto [n_vertices, n_hyperedges, n_pins, n_weights] = counts;
  if (n_weights != 0 && n_weights != n_hyperedges) { throw std::runtime_error("Binary incidence: bad hyperedge weight count"); }

  std::vector<OffsetT> offsets(n_vertices + 1);
  std::vector<IndexT> columns(n_pins);
  std::vector<ValueT> values(n_pins);
  formats::Incidence<ValueT, IndexT, OffsetT> result;
  result.hyperedge_weights.resize(n_weights);
  iss.read(reinterpret_cast<char*>(offsets.data()), offsets.size() * sizeof(OffsetT));
  iss.read(reinterpret_cast<char*>(columns.data()), columns.size() * sizeof(IndexT));
  iss.read(reinterpret_cast<char*>(values.data()), values.size() * sizeof(ValueT));
  iss.read(reinterpret_cast<char*>(result.hyperedge_weights.data()), n_weights * sizeof(ValueT));
  if (!iss) { throw std::runtime_error("Truncated binary incidence"); }
  if (offsets.front() != 0 || static_cast<size_t>(offsets.back()) != n_pins) { throw std::runtime_error("Binary incidence: inconsistent row offsets"); }

  result.pins = formats::CSR<ValueT, IndexT, OffsetT>(std::move(offsets), std::move(columns), std::move(values));
  result.n_hyperedges = static_cast<IndexT>(n_hyperedges);
  if (properties) {
    properties->weighted_pins = (flags & detail::binary::weighted_pins_mask) != 0;
    properties->weighted_hyperedges = (flags & detail::binary::weighted_hyperedges_mask) != 0;
  }
  return result;
}

} // namespace incidence
} // namespace io
} // namespace sygraph
