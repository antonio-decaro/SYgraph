// Sparse linear algebra strategy for s-connected components: the overlap matrix C = H^T H (m x m, C(f, e) = |f ∩ e|)
// with cuSPARSE SpGEMM, then the components of the graph {(f, e) : f < e, C(f, e) >= s} with a GPU union-find over the
// entries of C (cuSPARSE has no connected components). SpGEMM materialises every overlapping pair whatever s is.
//
// Timed (host clock, device synchronised on both sides): SpGEMM (work estimation, compute, copy, with their buffers)
// and the union-find. H and H^T are already on the device. When an allocation fails the program prints OOM, with the
// number of nonzeros of C when cuSPARSE got that far, otherwise the upper bound sum_v deg(v)^2, and exits with 3.
//
// Build: nvcc -O3 -std=c++17 -arch=sm_70 spla_scc.cu -lcusparse -o spla_scc
// Usage: spla_scc <hypergraph.hgr|.bin> [-s s] [--bfs source] [-c]
//
// With --bfs, s-BFS instead of components: the same C, then a level-synchronous BFS over the hyperedges from the source,
// following the entries of C with value >= s (off the diagonal). SpGEMM is reported as the conversion time, the BFS
// as the compute time.
#include "../../s_overlap/hgr.hpp"

#include <cuda_runtime.h>
#include <cusparse.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#define CK(x)                                                                                                                                        \
  do {                                                                                                                                               \
    auto _e = static_cast<int>(x);                                                                                                                   \
    if (_e != 0) {                                                                                                                                   \
      std::fprintf(stderr, "error %d at %s:%d (%s)\n", _e, __FILE__, __LINE__, #x);                                                                 \
      std::exit(2);                                                                                                                                  \
    }                                                                                                                                                \
  } while (0)

namespace {

double projected_nnz = 0; // upper bound of nnz(C), printed on OOM

[[noreturn]] void oom(const char* what, double nnz) {
  std::printf("Projected C nnz: %.0f\nOOM: %s\n", nnz, what);
  std::exit(3);
}

/// cudaMalloc that reports OOM instead of failing.
template<typename T>
T* alloc(size_t count, const char* what, double nnz) {
  void* p = nullptr;
  if (cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T)) != cudaSuccess) {
    cudaGetLastError();
    oom(what, nnz);
  }
  return static_cast<T*>(p);
}

/// cuSPARSE call whose failure is an out-of-resources condition.
void soft(cusparseStatus_t st, const char* what, double nnz) {
  if (st == CUSPARSE_STATUS_SUCCESS) { return; }
  if (st == CUSPARSE_STATUS_ALLOC_FAILED || st == CUSPARSE_STATUS_INSUFFICIENT_RESOURCES) { oom(what, nnz); }
  std::fprintf(stderr, "cuSPARSE error %d in %s\n", static_cast<int>(st), what);
  std::exit(2);
}

__device__ unsigned int findRoot(unsigned int* parent, unsigned int x) {
  while (true) {
    unsigned int p = atomicAdd(&parent[x], 0u);
    if (p == x) { return x; }
    x = p;
  }
}

__global__ void unionAbove(const int* rowptr, const int* col, const float* val, int rows, float s, unsigned int* parent) {
  for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x) {
    for (int k = rowptr[r]; k < rowptr[r + 1]; ++k) {
      if (col[k] <= r || val[k] < s) { continue; }
      unsigned int a = r, b = col[k];
      while (true) {
        a = findRoot(parent, a);
        b = findRoot(parent, b);
        if (a == b) { break; }
        if (a > b) {
          unsigned int t = a;
          a = b;
          b = t;
        }
        if (atomicCAS(&parent[b], b, a) == b) { break; }
      }
    }
  }
}

/// One s-BFS level: every hyperedge on level `cur` labels its unlabelled s-neighbours with cur + 1.
__global__ void sbfsLevel(const int* rowptr, const int* col, const float* val, int rows, float s, int* level, int cur, unsigned int* count) {
  for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x) {
    if (level[r] != cur) { continue; }
    for (int k = rowptr[r]; k < rowptr[r + 1]; ++k) {
      const int e = col[k];
      if (e == r || val[k] < s || level[e] != -1) { continue; }
      if (atomicCAS(&level[e], -1, cur + 1) == -1) { atomicAdd(count, 1u); }
    }
  }
}

__global__ void initParent(unsigned int* parent, int m) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m; i += gridDim.x * blockDim.x) { parent[i] = i; }
}

__global__ void flatten(unsigned int* parent, int m) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m; i += gridDim.x * blockDim.x) {
    unsigned int r = i;
    while (parent[r] != r) { r = parent[r]; }
    parent[i] = r;
  }
}

/// Host reference: union-find over the pairs with overlap >= s.
std::vector<unsigned int> hostComponents(const Incidence& h, unsigned int s) {
  std::vector<unsigned int> parent(h.m), mark(h.m, UINT32_MAX), cnt(h.m, 0);
  for (unsigned int i = 0; i < h.m; ++i) { parent[i] = i; }
  auto find = [&](unsigned int x) {
    while (parent[x] != x) { x = parent[x] = parent[parent[x]]; }
    return x;
  };
  std::vector<unsigned int> touched;
  for (unsigned int f = 0; f < h.m; ++f) {
    touched.clear();
    for (auto p = h.eptr[f]; p < h.eptr[f + 1]; ++p) {
      auto v = h.eidx[p];
      for (auto q = h.vptr[v]; q < h.vptr[v + 1]; ++q) {
        auto e = h.vidx[q];
        if (e <= f) { continue; }
        if (mark[e] != f) {
          mark[e] = f;
          cnt[e] = 0;
          touched.push_back(e);
        }
        ++cnt[e];
      }
    }
    for (auto e : touched) {
      if (cnt[e] >= s) {
        auto a = find(f), b = find(e);
        if (a != b) { parent[std::max(a, b)] = std::min(a, b); }
      }
    }
  }
  for (unsigned int i = 0; i < h.m; ++i) { parent[i] = find(i); }
  return parent;
}

/// Host reference: s-BFS levels over the pairs with overlap >= s.
std::vector<int> hostSbfs(const Incidence& h, unsigned int s, unsigned int source) {
  std::vector<int> level(h.m, -1);
  std::vector<unsigned int> mark(h.m, UINT32_MAX), cnt(h.m, 0), touched, queue{source};
  level[source] = 0;
  for (size_t head = 0; head < queue.size(); ++head) {
    const unsigned int f = queue[head];
    touched.clear();
    for (auto p = h.eptr[f]; p < h.eptr[f + 1]; ++p) {
      auto v = h.eidx[p];
      for (auto q = h.vptr[v]; q < h.vptr[v + 1]; ++q) {
        auto e = h.vidx[q];
        if (e == f) { continue; }
        if (mark[e] != f) {
          mark[e] = f;
          cnt[e] = 0;
          touched.push_back(e);
        }
        ++cnt[e];
      }
    }
    for (auto e : touched) {
      if (cnt[e] >= s && level[e] == -1) {
        level[e] = level[f] + 1;
        queue.push_back(e);
      }
    }
  }
  return level;
}

void printComponents(const std::vector<unsigned int>& labels) {
  std::vector<unsigned int> sorted = labels;
  std::sort(sorted.begin(), sorted.end());
  size_t total = 0, nontrivial = 0;
  for (size_t i = 0; i < sorted.size();) {
    size_t j = i;
    while (j < sorted.size() && sorted[j] == sorted[i]) { ++j; }
    ++total;
    nontrivial += j - i > 1;
    i = j;
  }
  std::printf("s-components: %zu, non-trivial: %zu\n", total, nontrivial);
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <hypergraph.hgr|.bin> [-s s] [--bfs source] [-c]\n", argv[0]);
    return 1;
  }
  unsigned int s = 2;
  bool check = false;
  long long bfs_source = -1;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-s" && i + 1 < argc) {
      s = std::stoul(argv[++i]);
    } else if (a == "--bfs" && i + 1 < argc) {
      bfs_source = std::stoll(argv[++i]);
    } else if (a == "-c") {
      check = true;
    } else {
      std::fprintf(stderr, "unknown argument %s\n", argv[i]);
      return 1;
    }
  }
  const Incidence h = readInput(argv[1]);
  if (h.eidx.size() > INT32_MAX) {
    std::fprintf(stderr, "more than 2^31 pins\n");
    return 2;
  }
  const int n = h.n, m = h.m, pins = static_cast<int>(h.eidx.size());
  for (uint32_t v = 0; v < h.n; ++v) {
    double d = h.vptr[v + 1] - h.vptr[v];
    projected_nnz += d * d;
  }
  std::fprintf(stderr, "[*] %d vertices, %d hyperedges, %d pins, s = %u, nnz(C) <= %.0f\n", n, m, pins, s, projected_nnz);

  cusparseHandle_t handle;
  CK(cusparseCreate(&handle));
  int* dA_p = alloc<int>(m + 1, "H^T", projected_nnz);
  int* dA_i = alloc<int>(pins, "H^T", projected_nnz);
  int* dB_p = alloc<int>(n + 1, "H", projected_nnz);
  int* dB_i = alloc<int>(pins, "H", projected_nnz);
  float* ones = alloc<float>(pins, "values", projected_nnz);
  {
    std::vector<float> host_ones(pins, 1.0f);
    CK(cudaMemcpy(ones, host_ones.data(), pins * sizeof(float), cudaMemcpyHostToDevice));
  }
  CK(cudaMemcpy(dA_p, h.eptr.data(), (m + 1) * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dA_i, h.eidx.data(), pins * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dB_p, h.vptr.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dB_i, h.vidx.data(), pins * sizeof(int), cudaMemcpyHostToDevice));
  unsigned int* parent = alloc<unsigned int>(m, "parent", projected_nnz);
  CK(cudaDeviceSynchronize());

  auto t0 = std::chrono::steady_clock::now();
  cusparseSpMatDescr_t A, B, C;
  CK(cusparseCreateCsr(&A, m, n, pins, dA_p, dA_i, ones, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
  CK(cusparseCreateCsr(&B, n, m, pins, dB_p, dB_i, ones, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
  CK(cusparseCreateCsr(&C, m, m, 0, nullptr, nullptr, nullptr, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
  cusparseSpGEMMDescr_t desc;
  CK(cusparseSpGEMM_createDescr(&desc));
  const float alpha = 1.0f, beta = 0.0f;
  const auto op = CUSPARSE_OPERATION_NON_TRANSPOSE;
  size_t b1 = 0, b2 = 0;
  soft(cusparseSpGEMM_workEstimation(handle, op, op, &alpha, A, B, &beta, C, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, desc, &b1, nullptr),
       "SpGEMM work estimation", projected_nnz);
  void* w1 = alloc<char>(b1, "SpGEMM work-estimation buffer", projected_nnz);
  soft(cusparseSpGEMM_workEstimation(handle, op, op, &alpha, A, B, &beta, C, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, desc, &b1, w1),
       "SpGEMM work estimation", projected_nnz);
  soft(cusparseSpGEMM_compute(handle, op, op, &alpha, A, B, &beta, C, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, desc, &b2, nullptr), "SpGEMM compute",
       projected_nnz);
  void* w2 = alloc<char>(b2, "SpGEMM compute buffer", projected_nnz);
  soft(cusparseSpGEMM_compute(handle, op, op, &alpha, A, B, &beta, C, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, desc, &b2, w2), "SpGEMM compute",
       projected_nnz);
  int64_t rows, cols, cnnz;
  CK(cusparseSpMatGetSize(C, &rows, &cols, &cnnz));
  std::printf("C nnz: %lld\n", static_cast<long long>(cnnz));
  if (cnnz > INT32_MAX) { oom("C has more than 2^31 nonzeros (32-bit indices)", static_cast<double>(cnnz)); }
  int* dC_p = alloc<int>(m + 1, "C", static_cast<double>(cnnz));
  int* dC_i = alloc<int>(cnnz, "C", static_cast<double>(cnnz));
  float* dC_v = alloc<float>(cnnz, "C", static_cast<double>(cnnz));
  CK(cusparseCsrSetPointers(C, dC_p, dC_i, dC_v));
  soft(cusparseSpGEMM_copy(handle, op, op, &alpha, A, B, &beta, C, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, desc), "SpGEMM copy",
       static_cast<double>(cnnz));
  CK(cudaDeviceSynchronize());
  double t_spgemm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  if (bfs_source >= 0) {
    if (bfs_source >= m) {
      std::fprintf(stderr, "source %lld out of range\n", bfs_source);
      return 1;
    }
    int* level = alloc<int>(m, "level", static_cast<double>(cnnz));
    unsigned int* count = alloc<unsigned int>(1, "count", static_cast<double>(cnnz));
    CK(cudaDeviceSynchronize());
    auto tb = std::chrono::steady_clock::now();
    CK(cudaMemset(level, 0xff, m * sizeof(int)));
    const int zero = 0;
    CK(cudaMemcpy(level + bfs_source, &zero, sizeof(int), cudaMemcpyHostToDevice));
    int levels = 0;
    size_t reached = 1;
    for (unsigned int added = 1; added > 0; ++levels) {
      CK(cudaMemset(count, 0, sizeof(unsigned int)));
      sbfsLevel<<<4096, 256>>>(dC_p, dC_i, dC_v, m, static_cast<float>(s), level, levels, count);
      CK(cudaMemcpy(&added, count, sizeof(unsigned int), cudaMemcpyDeviceToHost));
      reached += added;
    }
    CK(cudaGetLastError());
    double t_bfs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count();
    std::printf("source hyperedge: %lld, levels: %d, reached hyperedges: %zu/%d\n", bfs_source, levels, reached, m);
    bool ok = true;
    if (check) {
      std::vector<int> lv(m);
      CK(cudaMemcpy(lv.data(), level, m * sizeof(int), cudaMemcpyDeviceToHost));
      ok = hostSbfs(h, s, static_cast<unsigned int>(bfs_source)) == lv;
      std::printf("Validation: [%s]\n", ok ? "OK" : "FAILED");
    }
    std::printf("Conversion Time: %.3f ms\nCompute Time: %.3f ms\n", t_spgemm, t_bfs);
    std::printf("Algorithm Time: %.3f ms\n", t_spgemm + t_bfs);
    return ok ? 0 : 1;
  }

  auto t1 = std::chrono::steady_clock::now();
  initParent<<<1024, 256>>>(parent, m);
  unionAbove<<<4096, 256>>>(dC_p, dC_i, dC_v, m, static_cast<float>(s), parent);
  flatten<<<1024, 256>>>(parent, m);
  CK(cudaDeviceSynchronize());
  CK(cudaGetLastError());
  double t_cc = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();

  std::vector<unsigned int> labels(m);
  CK(cudaMemcpy(labels.data(), parent, m * sizeof(unsigned int), cudaMemcpyDeviceToHost));
  printComponents(labels);
  bool ok = true;
  if (check) {
    ok = hostComponents(h, s) == labels; // both label each hyperedge with the smallest id of its component
    std::printf("Validation: [%s]\n", ok ? "OK" : "FAILED");
  }
  std::printf("SpGEMM: %.3f ms, union-find: %.3f ms\n", t_spgemm, t_cc);
  std::printf("Algorithm Time: %.3f ms\n", t_spgemm + t_cc);
  return ok ? 0 : 1;
}
