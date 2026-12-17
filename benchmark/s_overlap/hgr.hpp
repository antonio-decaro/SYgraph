// Minimal hMETIS .hgr reader shared by the s-overlap baselines: builds both CSR sides of the incidence matrix.
#pragma once

#include <cstdint>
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
  h.vptr.assign(h.n + 1, 0);
  for (auto v : h.eidx) { h.vptr[v + 1]++; }
  for (uint32_t v = 0; v < h.n; ++v) { h.vptr[v + 1] += h.vptr[v]; }
  h.vidx.resize(h.eidx.size());
  std::vector<uint32_t> pos(h.vptr.begin(), h.vptr.end() - 1);
  for (uint32_t e = 0; e < h.m; ++e) {
    for (auto p = h.eptr[e]; p < h.eptr[e + 1]; ++p) { h.vidx[pos[h.eidx[p]]++] = e; }
  }
  return h;
}
