// Sparse linear algebra on the CPU: SuiteSparse:GraphBLAS (OpenMP) and LAGraph, the CPU counterpart of the cuSPARSE
// programs (spla_bfs_pr.cu, spla_scc.cu).
//   s = 1: BFS from a vertex on the incidence matrix: per level e = q H (masked by the hyperedges not yet visited),
//          then q = e H^T (masked by the vertices not yet visited), with the ANY_PAIR semiring. H and H^T are packed
//          from the CSR arrays of the input. Reached = visited vertices + hyperedges (as on the star expansion).
//   s >= 2: overlap matrix C = H^T H (PLUS_PAIR), entries >= s off the diagonal (GrB_select), then LAGraph's BFS
//          (LAGr_BreadthFirstSearch, direction-optimising) from a hyperedge on that s-line adjacency.
// Conversion: packing H and H^T (64-bit index copies), plus C and the select for s >= 2. Compute: the BFS, median of
// -r runs after one untimed run (GraphBLAS compiles its JIT kernels on first use). Exit 3 on out of memory.
// Build: see run_frameworks.sh (links -lgraphblas -llagraph).
#include "host_graph.hpp"

extern "C" {
#include <suitesparse/LAGraph.h>
}

#include <algorithm>
#include <cstdlib>
#include <cstring>

#define TRY(x)                                                                                                                                       \
  do {                                                                                                                                               \
    int _i = (x);                                                                                                                                    \
    if (_i == GrB_OUT_OF_MEMORY) {                                                                                                                   \
      std::printf("OOM: %s\n", #x);                                                                                                                  \
      std::exit(3);                                                                                                                                  \
    }                                                                                                                                                \
    if (_i < 0) {                                                                                                                                    \
      std::fprintf(stderr, "GraphBLAS error %d at %s:%d: %s\n", _i, __FILE__, __LINE__, #x);                                                         \
      std::exit(2);                                                                                                                                  \
    }                                                                                                                                                \
  } while (0)

namespace {

GrB_Matrix pack(uint64_t rows, uint64_t cols, const std::vector<uint32_t>& ptr, const std::vector<uint32_t>& idx) {
  GrB_Matrix A;
  TRY(GrB_Matrix_new(&A, GrB_BOOL, rows, cols));
  auto* p = static_cast<uint64_t*>(std::malloc((rows + 1) * 8));
  auto* j = static_cast<uint64_t*>(std::malloc(std::max<size_t>(idx.size(), 1) * 8));
  auto* x = static_cast<bool*>(std::malloc(1));
  if (!p || !j || !x) {
    std::printf("OOM: host arrays\n");
    std::exit(3);
  }
  *x = true;
#pragma omp parallel for
  for (uint64_t r = 0; r <= rows; ++r) { p[r] = ptr[r]; }
#pragma omp parallel for
  for (uint64_t k = 0; k < idx.size(); ++k) { j[k] = idx[k]; }
  void* xv = x;
  TRY(GxB_Matrix_pack_CSR(A, &p, &j, &xv, (rows + 1) * 8, std::max<size_t>(idx.size(), 1) * 8, 1, true, false, nullptr));
  return A;
}

/// s = 1: alternating masked vxm over H and H^T; returns reached vertices + hyperedges.
uint64_t bipartiteBfs(GrB_Matrix H, GrB_Matrix Ht, uint64_t n, uint64_t m, uint64_t src) {
  GrB_Vector q, e, vv, ve;
  TRY(GrB_Vector_new(&q, GrB_BOOL, n));
  TRY(GrB_Vector_new(&e, GrB_BOOL, m));
  TRY(GrB_Vector_new(&vv, GrB_BOOL, n));
  TRY(GrB_Vector_new(&ve, GrB_BOOL, m));
  TRY(GrB_Vector_setElement_BOOL(q, true, src));
  TRY(GrB_Vector_setElement_BOOL(vv, true, src));
  uint64_t nq = 1;
  while (nq > 0) {
    // e<!ve, replace> = q H ; ve |= e
    TRY(GrB_vxm(e, ve, nullptr, GxB_ANY_PAIR_BOOL, q, H, GrB_DESC_RSC));
    TRY(GrB_Vector_assign_BOOL(ve, e, nullptr, true, GrB_ALL, m, GrB_DESC_S));
    // q<!vv, replace> = e H^T ; vv |= q
    TRY(GrB_vxm(q, vv, nullptr, GxB_ANY_PAIR_BOOL, e, Ht, GrB_DESC_RSC));
    TRY(GrB_Vector_assign_BOOL(vv, q, nullptr, true, GrB_ALL, n, GrB_DESC_S));
    TRY(GrB_Vector_nvals(&nq, q));
  }
  uint64_t a = 0, b = 0;
  TRY(GrB_Vector_nvals(&a, vv));
  TRY(GrB_Vector_nvals(&b, ve));
  GrB_Vector_free(&q);
  GrB_Vector_free(&e);
  GrB_Vector_free(&vv);
  GrB_Vector_free(&ve);
  return a + b;
}

} // namespace

int main(int argc, char** argv) {
  DriverArgs a = parseDriverArgs(argc, argv);
  char msg[LAGRAPH_MSG_LEN];
  TRY(LAGraph_Init(msg));
  const Incidence h = readInput(a.path);
  const uint64_t n = h.n, m = h.m;
  std::printf("[*] %u vertices, %u hyperedges, %zu pins, s = %u, threads %d\n", h.n, h.m, h.eidx.size(), a.s, omp_get_max_threads());

  auto t0 = std::chrono::steady_clock::now();
  GrB_Matrix H = pack(n, m, h.vptr, h.vidx);
  GrB_Matrix Ht = pack(m, n, h.eptr, h.eidx);
  LAGraph_Graph G = nullptr;
  if (a.s >= 2) {
    GrB_Matrix C;
    TRY(GrB_Matrix_new(&C, GrB_UINT32, m, m));
    TRY(GrB_mxm(C, nullptr, nullptr, GxB_PLUS_PAIR_UINT32, Ht, H, nullptr));
    GrB_Matrix_free(&H);
    GrB_Matrix_free(&Ht);
    uint64_t cnz = 0;
    TRY(GrB_Matrix_nvals(&cnz, C));
    std::printf("C nnz: %llu\n", static_cast<unsigned long long>(cnz));
    TRY(GrB_Matrix_select_UINT32(C, nullptr, nullptr, GrB_VALUEGE_UINT32, C, a.s, nullptr));
    TRY(GrB_Matrix_select_INT64(C, nullptr, nullptr, GrB_OFFDIAG, C, 0, nullptr));
    GrB_Matrix A;
    TRY(GrB_Matrix_new(&A, GrB_BOOL, m, m));
    TRY(GrB_Matrix_assign_BOOL(A, C, nullptr, true, GrB_ALL, m, GrB_ALL, m, GrB_DESC_S));
    GrB_Matrix_free(&C);
    TRY(GrB_Matrix_wait(A, GrB_MATERIALIZE));
    TRY(LAGraph_New(&G, &A, LAGraph_ADJACENCY_UNDIRECTED, msg));
    TRY(LAGraph_Cached_OutDegree(G, msg));
    uint64_t e = 0;
    TRY(GrB_Matrix_nvals(&e, G->A));
    std::printf("s-line graph: %llu directed edges\n", static_cast<unsigned long long>(e));
  } else {
    TRY(GrB_Matrix_wait(H, GrB_MATERIALIZE));
    TRY(GrB_Matrix_wait(Ht, GrB_MATERIALIZE));
  }
  const double conv = msSince(t0);

  std::vector<double> times;
  uint64_t reached = 0;
  for (int r = 0; r <= a.runs; ++r) {
    auto t1 = std::chrono::steady_clock::now();
    if (a.s >= 2) {
      GrB_Vector level = nullptr;
      TRY(LAGr_BreadthFirstSearch(&level, nullptr, G, a.source, msg));
      TRY(GrB_Vector_nvals(&reached, level));
      if (r > 0) { times.push_back(msSince(t1)); }
      GrB_Vector_free(&level);
    } else {
      reached = bipartiteBfs(H, Ht, n, m, a.source);
      if (r > 0) { times.push_back(msSince(t1)); }
    }
  }
  std::sort(times.begin(), times.end());
  std::printf("Reached: %llu\n", static_cast<unsigned long long>(reached));
  std::printf("Conversion Time: %.3f ms\nCompute Time: %.3f ms\n", conv, times[times.size() / 2]);
  return 0;
}
