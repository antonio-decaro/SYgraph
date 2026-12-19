// Expands a hypergraph into the two graphs that let a graph framework process it, and writes them in SYgraph's binary
// CSR format (benchmark/tools/sygraph_bin.py describes it):
//
//   star expansion   (--star)   bipartite graph with n + m vertices: vertex v is node v, hyperedge e is node n + e, and
//                               every pin (v, e) is stored in both directions (2 * pins edges);
//   clique expansion (--clique) graph on the n vertices with an edge u - v whenever u and v share a hyperedge,
//                               deduplicated, symmetric, without self loops.
//
// The clique expansion can be quadratic in the hyperedge sizes, so it is sized before it is built: the upper bound
// sum_e |e| (|e| - 1), then the exact deduplicated count when the work to count it (sum_e |e|^2) is affordable. When the
// CSR would not fit the GPU memory (--gpu-bytes) or 32-bit offsets, the graph is not built and the input is reported as
// OOM with the projected size.
//
// It also runs a host BFS on the hypergraph from --source, so that the GPU runs of every strategy can be checked
// against the same reached-vertex count and number of levels.
//
// Everything measured goes to --stats as one JSON object.
//
// Build: g++ -O3 -fopenmp -std=c++17 -o hg_expand hg_expand.cpp (run_strategies.sh does it).

#include "../../s_overlap/hgr.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr uint64_t csr_magic = 0x5359475243535201ULL;

double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

/// Bytes of a SYgraph CSR on the device: uint32 offsets, uint32 column indices, float values.
uint64_t csr_bytes(uint64_t rows, uint64_t nnz) { return 4 * (rows + 1) + 8 * nnz; }

/// Writes a CSR whose rows are produced by fill(row, out) into out[0..degree(row)); the values are all 1.
template<typename Degree, typename Fill>
void write_csr(const std::string& path, uint64_t rows, Degree degree, Fill fill) {
  std::vector<uint32_t> offsets(rows + 1, 0);
  for (uint64_t r = 0; r < rows; ++r) { offsets[r + 1] = offsets[r] + static_cast<uint32_t>(degree(r)); }
  const uint64_t nnz = offsets[rows];
  std::vector<uint32_t> cols(nnz);
#pragma omp parallel for schedule(dynamic, 1024)
  for (uint64_t r = 0; r < rows; ++r) { fill(r, cols.data() + offsets[r]); }

  std::ofstream out(path, std::ios::binary);
  if (!out) { throw std::runtime_error("cannot write " + path); }
  uint64_t magic = csr_magic;
  uint8_t version = 1, flags = 0x2; // undirected (both directions stored), weighted (values all 1)
  uint16_t r16 = 0;
  uint32_t r32 = 0;
  uint64_t num_rows = rows + 1, num_nnz = nnz;
  out.write(reinterpret_cast<const char*>(&magic), 8);
  out.write(reinterpret_cast<const char*>(&version), 1);
  out.write(reinterpret_cast<const char*>(&flags), 1);
  out.write(reinterpret_cast<const char*>(&r16), 2);
  out.write(reinterpret_cast<const char*>(&r32), 4);
  out.write(reinterpret_cast<const char*>(&num_rows), 8);
  out.write(reinterpret_cast<const char*>(&num_nnz), 8);
  out.write(reinterpret_cast<const char*>(offsets.data()), offsets.size() * 4);
  out.write(reinterpret_cast<const char*>(cols.data()), cols.size() * 4);
  std::vector<float> ones(std::min<uint64_t>(nnz, 1 << 24), 1.0f);
  for (uint64_t done = 0; done < nnz;) {
    uint64_t k = std::min<uint64_t>(ones.size(), nnz - done);
    out.write(reinterpret_cast<const char*>(ones.data()), k * 4);
    done += k;
  }
  if (!out) { throw std::runtime_error("write failed: " + path); }
}

/// Distinct neighbours of every vertex in the clique expansion (excluding itself). Each thread keeps a marker array.
std::vector<uint32_t> clique_degrees(const Incidence& h) {
  std::vector<uint32_t> degree(h.n, 0);
#pragma omp parallel
  {
    std::vector<uint32_t> mark(h.n, UINT32_MAX);
#pragma omp for schedule(dynamic, 256)
    for (uint32_t v = 0; v < h.n; ++v) {
      uint32_t d = 0;
      mark[v] = v;
      for (auto p = h.vptr[v]; p < h.vptr[v + 1]; ++p) {
        auto e = h.vidx[p];
        for (auto q = h.eptr[e]; q < h.eptr[e + 1]; ++q) {
          auto u = h.eidx[q];
          if (mark[u] != v) {
            mark[u] = v;
            ++d;
          }
        }
      }
      degree[v] = d;
    }
  }
  return degree;
}

struct BfsResult {
  uint64_t reached_vertices = 0, reached_hyperedges = 0;
  uint32_t levels = 0; // number of frontiers expanded, as HypergraphBFS::run() counts them
  uint32_t max_level = 0;
};

BfsResult host_bfs(const Incidence& h, uint32_t source) {
  BfsResult r;
  std::vector<uint32_t> vl(h.n, UINT32_MAX);
  std::vector<uint8_t> ev(h.m, 0);
  std::vector<uint32_t> frontier{source}, next;
  vl[source] = 0;
  r.reached_vertices = 1;
  for (uint32_t level = 0; !frontier.empty(); ++level) {
    r.levels = level + 1;
    for (auto v : frontier) {
      for (auto p = h.vptr[v]; p < h.vptr[v + 1]; ++p) {
        auto e = h.vidx[p];
        if (ev[e]) { continue; }
        ev[e] = 1;
        ++r.reached_hyperedges;
        for (auto q = h.eptr[e]; q < h.eptr[e + 1]; ++q) {
          auto u = h.eidx[q];
          if (vl[u] == UINT32_MAX) {
            vl[u] = level + 1;
            next.push_back(u);
            ++r.reached_vertices;
            r.max_level = level + 1;
          }
        }
      }
    }
    std::swap(frontier, next);
    next.clear();
  }
  return r;
}

void usage() {
  std::cerr << "usage: hg_expand <hypergraph.hgr|.bin> --stats out.json [--star star.bin] [--clique clique.bin] [--hygra prefix] [--source s]\n"
               "                 [--gpu-bytes B] [--max-count-work W]\n";
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    usage();
    return 2;
  }
  std::string input = argv[1], stats_path, star_path, clique_path, hygra_prefix;
  uint32_t source = 0;
  uint64_t gpu_bytes = 32ULL << 30;
  double max_count_work = 2e12; // pin visits allowed to count the deduplicated clique edges
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) {
        usage();
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--stats") {
      stats_path = val();
    } else if (a == "--star") {
      star_path = val();
    } else if (a == "--hygra") {
      hygra_prefix = val();
    } else if (a == "--clique") {
      clique_path = val();
    } else if (a == "--source") {
      source = std::stoul(val());
    } else if (a == "--gpu-bytes") {
      gpu_bytes = std::stoull(val());
    } else if (a == "--max-count-work") {
      max_count_work = std::stod(val());
    } else {
      usage();
      return 2;
    }
  }
  if (stats_path.empty()) {
    usage();
    return 2;
  }

  auto t0 = std::chrono::steady_clock::now();
  Incidence h = readInput(input);
  const uint64_t pins = h.vidx.size();
  std::cerr << "[*] " << input << ": " << h.n << " vertices, " << h.m << " hyperedges, " << pins << " pins (" << seconds_since(t0) << " s)\n";

  // Hygra's binary hypergraph: <prefix>.config holds "nv mv nh mh"; .vidx/.hidx the 32-bit offsets of the vertex and
  // hyperedge sides, .vadj/.hadj their 32-bit adjacencies (Hygra built without -DLONG/-DEDGELONG).
  if (!hygra_prefix.empty()) {
    auto t = std::chrono::steady_clock::now();
    auto put = [&](const std::string& ext, const uint32_t* data, size_t count) {
      std::ofstream out(hygra_prefix + ext, std::ios::binary);
      out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(uint32_t)));
      if (!out) { std::cerr << "cannot write " << hygra_prefix << ext << "\n"; std::exit(1); }
    };
    std::ofstream(hygra_prefix + ".config") << h.n << " " << pins << " " << h.m << " " << pins << "\n";
    put(".vidx", h.vptr.data(), h.n);
    put(".vadj", h.vidx.data(), pins);
    put(".hidx", h.eptr.data(), h.m);
    put(".hadj", h.eidx.data(), pins);
    std::cerr << "[*] Hygra binary written to " << hygra_prefix << ".* (" << seconds_since(t) << " s)\n";
  }

  uint64_t max_card = 0;
  double sum_sq = 0, upper = 0; // as doubles: they can exceed 2^64 on skewed inputs
  for (uint32_t e = 0; e < h.m; ++e) {
    uint64_t c = h.eptr[e + 1] - h.eptr[e];
    max_card = std::max(max_card, c);
    sum_sq += static_cast<double>(c) * c;
    upper += static_cast<double>(c) * (c > 0 ? c - 1 : 0);
  }

  auto t1 = std::chrono::steady_clock::now();
  BfsResult bfs = host_bfs(h, source);
  double bfs_s = seconds_since(t1);

  // Star expansion: always representable when 2 * pins fits 32-bit offsets.
  const uint64_t star_nnz = 2 * pins;
  const uint64_t star_rows = static_cast<uint64_t>(h.n) + h.m;
  std::string star_status = csr_bytes(star_rows, star_nnz) > gpu_bytes ? "oom" : (star_nnz > UINT32_MAX ? "too_large_32bit" : "ok");
  if (!star_path.empty() && star_status == "ok") {
    auto t = std::chrono::steady_clock::now();
    const uint32_t n = h.n;
    write_csr(
        star_path, star_rows, [&](uint64_t r) { return r < n ? h.vptr[r + 1] - h.vptr[r] : h.eptr[r - n + 1] - h.eptr[r - n]; },
        [&](uint64_t r, uint32_t* out) {
          if (r < n) {
            for (auto p = h.vptr[r]; p < h.vptr[r + 1]; ++p) { *out++ = n + h.vidx[p]; }
          } else {
            auto e = r - n;
            for (auto p = h.eptr[e]; p < h.eptr[e + 1]; ++p) { *out++ = h.eidx[p]; }
          }
        });
    std::cerr << "[*] star expansion written to " << star_path << " (" << seconds_since(t) << " s)\n";
  }

  // Clique expansion: size it, then build it only if it fits.
  double clique_nnz = -1; // exact deduplicated count, -1 when not counted
  std::string clique_status;
  double clique_bytes_upper = 4.0 * (h.n + 1) + 8.0 * upper;
  std::vector<uint32_t> cdeg;
  double count_s = 0;
  if (clique_bytes_upper > gpu_bytes && sum_sq > max_count_work) {
    clique_status = "oom"; // even counting is too expensive; the upper bound is the projection
  } else {
    auto t = std::chrono::steady_clock::now();
    cdeg = clique_degrees(h);
    count_s = seconds_since(t);
    clique_nnz = 0;
    for (auto d : cdeg) { clique_nnz += d; }
    double bytes = 4.0 * (h.n + 1) + 8.0 * clique_nnz;
    clique_status = bytes > gpu_bytes ? "oom" : (clique_nnz > UINT32_MAX ? "too_large_32bit" : "ok");
    std::cerr << "[*] clique expansion: " << static_cast<uint64_t>(clique_nnz) << " directed edges (" << count_s << " s)\n";
  }
  if (!clique_path.empty() && clique_status == "ok") {
    auto t = std::chrono::steady_clock::now();
    // Thread-private marker arrays, one per OpenMP thread of write_csr's parallel loop.
    std::vector<std::vector<uint32_t>> marks(omp_get_max_threads());
    write_csr(
        clique_path, h.n, [&](uint64_t r) { return cdeg[r]; },
        [&](uint64_t r, uint32_t* out) {
          auto& mark = marks[omp_get_thread_num()];
          if (mark.empty()) { mark.assign(h.n, UINT32_MAX); }
          const auto v = static_cast<uint32_t>(r);
          uint32_t* begin = out;
          mark[v] = v;
          for (auto p = h.vptr[v]; p < h.vptr[v + 1]; ++p) {
            auto e = h.vidx[p];
            for (auto q = h.eptr[e]; q < h.eptr[e + 1]; ++q) {
              auto u = h.eidx[q];
              if (mark[u] != v) {
                mark[u] = v;
                *out++ = u;
              }
            }
          }
          std::sort(begin, out);
        });
    std::cerr << "[*] clique expansion written to " << clique_path << " (" << seconds_since(t) << " s)\n";
  }

  std::ofstream js(stats_path);
  js.precision(17);
  js << "{\n"
     << "  \"input\": \"" << input << "\",\n"
     << "  \"vertices\": " << h.n << ",\n"
     << "  \"hyperedges\": " << h.m << ",\n"
     << "  \"pins\": " << pins << ",\n"
     << "  \"max_cardinality\": " << max_card << ",\n"
     << "  \"sum_card_sq\": " << sum_sq << ",\n"
     << "  \"star_vertices\": " << star_rows << ",\n"
     << "  \"star_edges\": " << star_nnz << ",\n"
     << "  \"star_csr_bytes\": " << csr_bytes(star_rows, star_nnz) << ",\n"
     << "  \"star_status\": \"" << star_status << "\",\n"
     << "  \"clique_edges_upper_bound\": " << upper << ",\n"
     << "  \"clique_csr_bytes_upper_bound\": " << clique_bytes_upper << ",\n"
     << "  \"clique_edges\": " << clique_nnz << ",\n"
     << "  \"clique_csr_bytes\": " << (clique_nnz >= 0 ? 4.0 * (h.n + 1) + 8.0 * clique_nnz : -1.0) << ",\n"
     << "  \"clique_count_seconds\": " << count_s << ",\n"
     << "  \"clique_status\": \"" << clique_status << "\",\n"
     << "  \"bfs_source\": " << source << ",\n"
     << "  \"bfs_reached_vertices\": " << bfs.reached_vertices << ",\n"
     << "  \"bfs_reached_hyperedges\": " << bfs.reached_hyperedges << ",\n"
     << "  \"bfs_levels\": " << bfs.levels << ",\n"
     << "  \"bfs_max_vertex_level\": " << bfs.max_level << ",\n"
     << "  \"bfs_host_seconds\": " << bfs_s << "\n"
     << "}\n";
  std::cerr << "[*] stats written to " << stats_path << " (total " << seconds_since(t0) << " s)\n";
  return 0;
}
