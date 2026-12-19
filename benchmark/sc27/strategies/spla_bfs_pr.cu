// Sparse linear algebra strategy: BFS and PageRank on a hypergraph expressed as SpMVs with its incidence matrix H
// (n x m, H(v, e) = 1 when v is a pin of e), with cuSPARSE.
//
// Both H and H^T are stored as CSR (the transposed SpMV on a CSR is much slower in cuSPARSE, and a GraphBLAS backend
// would keep both too), so the device holds the same two sides as SYgraph's native hypergraph.
//
//   BFS, per level:   y = H^T x (hyperedges touched by the frontier), y masked by the unvisited hyperedges,
//                     x' = H y, masked by the unvisited vertices; the vertices left get level + 1.
//   PageRank, per iteration (the formula of sygraph::algorithms::HypergraphPR, unweighted hyperedges):
//                     t = rank / d (d = vertex degree), y = H^T t, y(e) /= |e|, z = H y,
//                     rank' = (1 - a) / n + a * dangling / n + a * z; stop on the L1 change or after max-iter.
//
// Only the algorithm is timed (CUDA events), with H and H^T already on the device and the SpMV buffers allocated.
// One untimed warm-up run comes first, so the cuSPARSE lazy initialisation is not counted.
//
// Build: nvcc -O3 -std=c++17 -arch=sm_70 spla_bfs_pr.cu -lcusparse -o spla_bfs_pr
// Usage: spla_bfs_pr bfs|pr <hypergraph.hgr|.bin> [-s source] [--damping a] [--epsilon e] [--max-iter k] [-c]
#include "../../s_overlap/hgr.hpp"

#include <cuda_runtime.h>
#include <cusparse.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#define CK(x)                                                                                                                                        \
  do {                                                                                                                                               \
    auto _e = static_cast<int>(x);                                                                                                                                   \
    if (_e != 0) {                                                                                                                                   \
      std::fprintf(stderr, "error %d at %s:%d (%s)\n", _e, __FILE__, __LINE__, #x);                                                \
      std::exit(_e == static_cast<int>(cudaErrorMemoryAllocation) ? 3 : 2);                                                                                            \
    }                                                                                                                                                \
  } while (0)

namespace {

constexpr int kBlock = 256;
int blocks(size_t n) { return static_cast<int>(std::min<size_t>((n + kBlock - 1) / kBlock, 65535 * 8)); }

// ---- BFS kernels ----------------------------------------------------------------------------------------------------

__global__ void maskHyperedges(float* y, int m, unsigned char* evisited) {
  for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < m; e += gridDim.x * blockDim.x) {
    float v = 0.0f;
    if (y[e] != 0.0f && !evisited[e]) {
      evisited[e] = 1;
      v = 1.0f;
    }
    y[e] = v;
  }
}

__global__ void updateVertices(const float* z, float* x, int n, int* level, int next_level, unsigned int* count) {
  unsigned int c = 0;
  for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < n; v += gridDim.x * blockDim.x) {
    float f = 0.0f;
    if (z[v] != 0.0f && level[v] < 0) {
      level[v] = next_level;
      f = 1.0f;
      ++c;
    }
    x[v] = f;
  }
  if (c) { atomicAdd(count, c); }
}

// ---- PageRank kernels -----------------------------------------------------------------------------------------------

__global__ void scaleByDegree(const float* rank, const float* inv_degree, float* t, int n, float* dangling) {
  float d = 0.0f;
  for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < n; v += gridDim.x * blockDim.x) {
    float w = inv_degree[v];
    t[v] = rank[v] * w;
    if (w == 0.0f) { d += rank[v]; }
  }
  if (d != 0.0f) { atomicAdd(dangling, d); }
}

__global__ void scaleByCardinality(float* y, const float* inv_card, int m) {
  for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < m; e += gridDim.x * blockDim.x) { y[e] *= inv_card[e]; }
}

__global__ void updateRanks(const float* z, const float* rank, float* next, int n, float damping, float inv_n, const float* dangling, float* delta) {
  __shared__ float partial[kBlock];
  const float base = (1.0f - damping) * inv_n + damping * (*dangling) * inv_n;
  float diff = 0.0f;
  for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < n; v += gridDim.x * blockDim.x) {
    float r = base + damping * z[v];
    next[v] = r;
    diff += fabsf(r - rank[v]);
  }
  partial[threadIdx.x] = diff;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) { partial[threadIdx.x] += partial[threadIdx.x + s]; }
    __syncthreads();
  }
  if (threadIdx.x == 0) { atomicAdd(delta, partial[0]); }
}

// ---- Device incidence -----------------------------------------------------------------------------------------------

struct Csr {
  int rows = 0, cols = 0, nnz = 0;
  int *ptr = nullptr, *idx = nullptr;
  float* val = nullptr;
  cusparseSpMatDescr_t desc{};
};

Csr upload(const std::vector<uint32_t>& ptr, const std::vector<uint32_t>& idx, int rows, int cols, const float* ones_dev) {
  Csr c;
  c.rows = rows;
  c.cols = cols;
  c.nnz = static_cast<int>(idx.size());
  CK(cudaMalloc(&c.ptr, (rows + 1) * sizeof(int)));
  CK(cudaMalloc(&c.idx, std::max(c.nnz, 1) * sizeof(int)));
  CK(cudaMemcpy(c.ptr, ptr.data(), (rows + 1) * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(c.idx, idx.data(), c.nnz * sizeof(int), cudaMemcpyHostToDevice));
  c.val = const_cast<float*>(ones_dev); // every pin has value 1: both sides share one array of ones
  CK(cusparseCreateCsr(&c.desc, rows, cols, c.nnz, c.ptr, c.idx, c.val, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                       CUDA_R_32F));
  return c;
}

/// y = A x with a preallocated buffer.
struct SpMV {
  cusparseHandle_t handle;
  const Csr* A;
  cusparseDnVecDescr_t x{}, y{};
  void* buffer = nullptr;
  SpMV(cusparseHandle_t h, const Csr& a, float* xd, float* yd) : handle(h), A(&a) {
    CK(cusparseCreateDnVec(&x, a.cols, xd, CUDA_R_32F));
    CK(cusparseCreateDnVec(&y, a.rows, yd, CUDA_R_32F));
    const float one = 1.0f, zero = 0.0f;
    size_t bytes = 0;
    CK(cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, a.desc, x, &zero, y, CUDA_R_32F, CUSPARSE_SPMV_CSR_ALG1, &bytes));
    CK(cudaMalloc(&buffer, std::max<size_t>(bytes, 1)));
  }
  void operator()() const {
    const float one = 1.0f, zero = 0.0f;
    CK(cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, A->desc, x, &zero, y, CUDA_R_32F, CUSPARSE_SPMV_CSR_ALG1, buffer));
  }
};

// ---- Host references ------------------------------------------------------------------------------------------------

std::vector<int> hostBfs(const Incidence& h, uint32_t source) {
  std::vector<int> level(h.n, -1);
  std::vector<uint8_t> ev(h.m, 0);
  std::vector<uint32_t> frontier{source}, next;
  level[source] = 0;
  for (int l = 0; !frontier.empty(); ++l) {
    for (auto v : frontier) {
      for (auto p = h.vptr[v]; p < h.vptr[v + 1]; ++p) {
        auto e = h.vidx[p];
        if (ev[e]) { continue; }
        ev[e] = 1;
        for (auto q = h.eptr[e]; q < h.eptr[e + 1]; ++q) {
          auto u = h.eidx[q];
          if (level[u] < 0) {
            level[u] = l + 1;
            next.push_back(u);
          }
        }
      }
    }
    std::swap(frontier, next);
    next.clear();
  }
  return level;
}

std::vector<double> hostPr(const Incidence& h, double a, int iterations) {
  const size_t n = h.n, m = h.m;
  std::vector<double> rank(n, 1.0 / n), next(n), y(m);
  for (int it = 0; it < iterations; ++it) {
    double dangling = 0;
    for (size_t v = 0; v < n; ++v) {
      if (h.vptr[v + 1] == h.vptr[v]) { dangling += rank[v]; }
    }
    for (size_t e = 0; e < m; ++e) {
      double s = 0;
      for (auto p = h.eptr[e]; p < h.eptr[e + 1]; ++p) {
        auto v = h.eidx[p];
        s += rank[v] / (h.vptr[v + 1] - h.vptr[v]);
      }
      y[e] = h.eptr[e + 1] > h.eptr[e] ? s / (h.eptr[e + 1] - h.eptr[e]) : 0.0;
    }
    for (size_t v = 0; v < n; ++v) {
      double s = 0;
      for (auto p = h.vptr[v]; p < h.vptr[v + 1]; ++p) { s += y[h.vidx[p]]; }
      next[v] = (1 - a) / n + a * dangling / n + a * s;
    }
    std::swap(rank, next);
  }
  return rank;
}

void usage(const char* p) {
  std::fprintf(stderr, "usage: %s bfs|pr <hypergraph.hgr|.bin> [-s source] [--damping a] [--epsilon e] [--max-iter k] [-c]\n", p);
  std::exit(1);
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 3) { usage(argv[0]); }
  const std::string algo = argv[1], path = argv[2];
  if (algo != "bfs" && algo != "pr") { usage(argv[0]); }
  uint32_t source = 0;
  float damping = 0.85f, epsilon = 1e-6f;
  int max_iter = 100;
  bool check = false;
  for (int i = 3; i < argc; ++i) {
    std::string a = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) { usage(argv[0]); }
      return argv[++i];
    };
    if (a == "-s" || a == "--source") {
      source = std::stoul(val());
    } else if (a == "--damping") {
      damping = std::stof(val());
    } else if (a == "--epsilon") {
      epsilon = std::stof(val());
    } else if (a == "--max-iter") {
      max_iter = std::stoi(val());
    } else if (a == "-c" || a == "--validate") {
      check = true;
    } else {
      usage(argv[0]);
    }
  }

  const Incidence h = readInput(path);
  if (h.eidx.size() > INT32_MAX) {
    std::fprintf(stderr, "more than 2^31 pins: 32-bit cuSPARSE indices do not fit\n");
    return 2;
  }
  const int n = h.n, m = h.m, pins = static_cast<int>(h.eidx.size());
  std::fprintf(stderr, "[*] %d vertices, %d hyperedges, %d pins\n", n, m, pins);
  if (source >= h.n) {
    std::fprintf(stderr, "source %u out of range\n", source);
    return 1;
  }

  cusparseHandle_t handle;
  CK(cusparseCreate(&handle));
  CK(cudaDeviceSynchronize());
  const auto t_conv = std::chrono::steady_clock::now();
  float* ones;
  CK(cudaMalloc(&ones, std::max(pins, 1) * sizeof(float)));
  {
    std::vector<float> host_ones(pins, 1.0f);
    CK(cudaMemcpy(ones, host_ones.data(), pins * sizeof(float), cudaMemcpyHostToDevice));
  }
  Csr H = upload(h.vptr, h.vidx, n, m, ones);  // n x m: vertex rows
  Csr Ht = upload(h.eptr, h.eidx, m, n, ones); // m x n: hyperedge rows

  float *x, *y, *z;
  CK(cudaMalloc(&x, n * sizeof(float)));
  CK(cudaMalloc(&z, n * sizeof(float)));
  CK(cudaMalloc(&y, std::max(m, 1) * sizeof(float)));
  SpMV toEdges(handle, Ht, x, y);  // y = H^T x
  SpMV toVertices(handle, H, y, z); // z = H y
  CK(cudaDeviceSynchronize());
  // Conversion: H and H^T to the device, the SpMV descriptors and buffers (the reader builds both CSRs on the host).
  std::printf("Conversion Time: %.3f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_conv).count());

  cudaEvent_t start, stop;
  CK(cudaEventCreate(&start));
  CK(cudaEventCreate(&stop));
  float ms = 0;
  bool ok = true;

  if (algo == "bfs") {
    int* level;
    unsigned char* evisited;
    unsigned int* count;
    CK(cudaMalloc(&level, n * sizeof(int)));
    CK(cudaMalloc(&evisited, std::max(m, 1)));
    CK(cudaMalloc(&count, sizeof(unsigned int)));
    int levels = 0;
    auto run = [&]() {
      CK(cudaMemset(level, 0xff, n * sizeof(int)));
      CK(cudaMemset(evisited, 0, std::max(m, 1)));
      CK(cudaMemset(x, 0, n * sizeof(float)));
      const float one = 1.0f;
      const int zero = 0;
      CK(cudaMemcpy(x + source, &one, sizeof(float), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(level + source, &zero, sizeof(int), cudaMemcpyHostToDevice));
      CK(cudaDeviceSynchronize());
      CK(cudaEventRecord(start));
      levels = 0;
      for (unsigned int frontier = 1; frontier > 0;) {
        ++levels;
        toEdges();
        maskHyperedges<<<blocks(m), kBlock>>>(y, m, evisited);
        toVertices();
        CK(cudaMemsetAsync(count, 0, sizeof(unsigned int)));
        updateVertices<<<blocks(n), kBlock>>>(z, x, n, level, levels, count);
        CK(cudaMemcpy(&frontier, count, sizeof(unsigned int), cudaMemcpyDeviceToHost));
      }
      CK(cudaEventRecord(stop));
      CK(cudaEventSynchronize(stop));
      CK(cudaGetLastError());
      CK(cudaEventElapsedTime(&ms, start, stop));
    };
    run(); // warm-up
    run();
    std::vector<int> dev(n);
    CK(cudaMemcpy(dev.data(), level, n * sizeof(int), cudaMemcpyDeviceToHost));
    size_t reached = std::count_if(dev.begin(), dev.end(), [](int l) { return l >= 0; });
    std::printf("Levels: %d, reached vertices: %zu/%d, max level: %d\n", levels, reached, n, *std::max_element(dev.begin(), dev.end()));
    if (check) {
      auto ref = hostBfs(h, source);
      size_t bad = 0;
      for (int v = 0; v < n; ++v) { bad += ref[v] != dev[v]; }
      ok = bad == 0;
      std::printf("Validation: [%s] %zu mismatches\n", ok ? "OK" : "FAILED", bad);
    }
  } else {
    float *rank, *next, *inv_degree, *inv_card, *scalars;
    CK(cudaMalloc(&rank, n * sizeof(float)));
    CK(cudaMalloc(&next, n * sizeof(float)));
    CK(cudaMalloc(&inv_degree, n * sizeof(float)));
    CK(cudaMalloc(&inv_card, std::max(m, 1) * sizeof(float)));
    CK(cudaMalloc(&scalars, 2 * sizeof(float))); // dangling, delta
    {
      std::vector<float> inv(n);
      for (int v = 0; v < n; ++v) {
        auto d = h.vptr[v + 1] - h.vptr[v];
        inv[v] = d ? 1.0f / d : 0.0f;
      }
      CK(cudaMemcpy(inv_degree, inv.data(), n * sizeof(float), cudaMemcpyHostToDevice));
      inv.assign(std::max(m, 1), 0.0f);
      for (int e = 0; e < m; ++e) {
        auto c = h.eptr[e + 1] - h.eptr[e];
        inv[e] = c ? 1.0f / c : 0.0f;
      }
      CK(cudaMemcpy(inv_card, inv.data(), m * sizeof(float), cudaMemcpyHostToDevice));
    }
    int iterations = 0;
    auto run = [&]() {
      std::vector<float> init(n, 1.0f / n);
      CK(cudaMemcpy(rank, init.data(), n * sizeof(float), cudaMemcpyHostToDevice));
      CK(cudaDeviceSynchronize());
      CK(cudaEventRecord(start));
      for (iterations = 0; iterations < max_iter;) {
        CK(cudaMemsetAsync(scalars, 0, 2 * sizeof(float)));
        scaleByDegree<<<blocks(n), kBlock>>>(rank, inv_degree, x, n, scalars);
        toEdges();
        scaleByCardinality<<<blocks(m), kBlock>>>(y, inv_card, m);
        toVertices();
        updateRanks<<<blocks(n), kBlock>>>(z, rank, next, n, damping, 1.0f / n, scalars, scalars + 1);
        std::swap(rank, next);
        ++iterations;
        float delta;
        CK(cudaMemcpy(&delta, scalars + 1, sizeof(float), cudaMemcpyDeviceToHost));
        if (delta < epsilon) { break; }
      }
      CK(cudaEventRecord(stop));
      CK(cudaEventSynchronize(stop));
      CK(cudaGetLastError());
      CK(cudaEventElapsedTime(&ms, start, stop));
    };
    run(); // warm-up
    run();
    std::vector<float> dev(n);
    CK(cudaMemcpy(dev.data(), rank, n * sizeof(float), cudaMemcpyDeviceToHost));
    double sum = 0;
    for (auto r : dev) { sum += r; }
    std::printf("Iterations: %d, rank sum: %.6f\n", iterations, sum);
    if (check) {
      auto ref = hostPr(h, damping, iterations);
      double diff = 0;
      for (int v = 0; v < n; ++v) { diff = std::max(diff, std::abs(ref[v] - static_cast<double>(dev[v]))); }
      ok = diff < 1e-5;
      std::printf("Validation: [%s] max diff %.3e\n", ok ? "OK" : "FAILED", diff);
    }
  }
  std::printf("Algorithm Time: %.3f ms\n", ms);
  return ok ? 0 : 1;
}
