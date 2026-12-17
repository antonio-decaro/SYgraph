// Readers shared by the s-overlap baselines: hMETIS .hgr and SYgraph's binary incidence (.bin, written with
// uint32 offsets and indices and float pin values, as examples/ read it). Both build the two CSR sides.
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Incidence {
  uint32_t n = 0, m = 0;
  std::vector<uint32_t> eptr, eidx; // hyperedge -> vertices
  std::vector<uint32_t> vptr, vidx; // vertex -> hyperedges
};

inline void buildVertexSide(Incidence& h);

inline Incidence readHgr(const std::string& path) {
  std::ifstream in(path);
  if (!in) { throw std::runtime_error("cannot open " + path); }
  std::string line;
  auto next = [&]() {
    while (std::getline(in, line)) {
      if (!line.empty() && line[0] != '%') { return true; }
    }
    return false;
  };
  if (!next()) { throw std::runtime_error("empty file"); }
  Incidence h;
  std::istringstream hdr(line);
  hdr >> h.m >> h.n;
  h.eptr.reserve(h.m + 1);
  h.eptr.push_back(0);
  for (uint32_t e = 0; e < h.m; ++e) {
    if (!next()) { throw std::runtime_error("missing hyperedge lines"); }
    std::istringstream l(line);
    uint32_t v;
    while (l >> v) { h.eidx.push_back(v - 1); }
    h.eptr.push_back(static_cast<uint32_t>(h.eidx.size()));
  }
  buildVertexSide(h);
  return h;
}

/// @brief Builds the vertex side (vptr, vidx) from the hyperedge side; the lists come out sorted.
inline void buildVertexSide(Incidence& h) {
  h.vptr.assign(h.n + 1, 0);
  for (auto v : h.eidx) { h.vptr[v + 1]++; }
  for (uint32_t v = 0; v < h.n; ++v) { h.vptr[v + 1] += h.vptr[v]; }
  h.vidx.resize(h.eidx.size());
  std::vector<uint32_t> pos(h.vptr.begin(), h.vptr.end() - 1);
  for (uint32_t e = 0; e < h.m; ++e) {
    for (auto p = h.eptr[e]; p < h.eptr[e + 1]; ++p) { h.vidx[pos[h.eidx[p]]++] = e; }
  }
}

/// @brief Reads SYgraph's binary incidence (rows are vertices); see sygraph/io/read_incidence.hpp.
inline Incidence readBin(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) { throw std::runtime_error("cannot open " + path); }
  uint64_t magic = 0;
  uint8_t header[8];
  uint64_t counts[4];
  in.read(reinterpret_cast<char*>(&magic), 8);
  in.read(reinterpret_cast<char*>(header), 8);
  in.read(reinterpret_cast<char*>(counts), sizeof(counts));
  if (!in || magic != 0x5359474848475201ULL) { throw std::runtime_error("not a SYgraph binary incidence: " + path); }
  Incidence h;
  h.n = static_cast<uint32_t>(counts[0]);
  h.m = static_cast<uint32_t>(counts[1]);
  const uint64_t pins = counts[2];
  if (pins > UINT32_MAX) { throw std::runtime_error("more than 2^32 pins"); }
  h.vptr.resize(h.n + 1);
  h.vidx.resize(pins);
  in.read(reinterpret_cast<char*>(h.vptr.data()), h.vptr.size() * sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(h.vidx.data()), pins * sizeof(uint32_t));
  if (!in || h.vptr.back() != pins) { throw std::runtime_error("truncated or not uint32 offsets: " + path); }
  // hyperedge side by transposing
  h.eptr.assign(h.m + 1, 0);
  for (auto e : h.vidx) { h.eptr[e + 1]++; }
  for (uint32_t e = 0; e < h.m; ++e) { h.eptr[e + 1] += h.eptr[e]; }
  h.eidx.resize(pins);
  std::vector<uint32_t> pos(h.eptr.begin(), h.eptr.end() - 1);
  for (uint32_t v = 0; v < h.n; ++v) {
    for (auto p = h.vptr[v]; p < h.vptr[v + 1]; ++p) { h.eidx[pos[h.vidx[p]]++] = v; }
  }
  return h;
}

/// @brief Picks the reader by extension: .bin is SYgraph binary, anything else hMETIS.
inline Incidence readInput(const std::string& path) {
  return path.size() > 4 && path.compare(path.size() - 4, 4, ".bin") == 0 ? readBin(path) : readHgr(path);
}
