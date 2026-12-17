// GPU baseline for the s-overlap operator: the s-line graph as C = H^T H with cuSPARSE SpGEMM, then the entries above
// the diagonal with C(f, e) >= s are counted. This is the linear-algebra route: it materialises every overlapping pair
// (s = 1) whatever s is.
// Build: nvcc -O3 -std=c++17 -arch=sm_70 spgemm_sline.cu -lcusparse -o spgemm_sline
// Usage: spgemm_sline file.hgr s [reps]
#include "hgr.hpp"

#include <cuda_runtime.h>
#include <cusparse.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

#define CK(x)                                                                                                                                        \
  do {                                                                                                                                               \
    auto _e = (x);                                                                                                                                   \
    if (_e != 0) {                                                                                                                                   \
      std::fprintf(stderr, "error %d at %s:%d (%s)\n", static_cast<int>(_e), __FILE__, __LINE__, #x);                                                \
      std::exit(2);                                                                                                                                  \
    }                                                                                                                                                \
  } while (0)

__global__ void countAbove(const int* rowptr, const int* col, const float* val, int rows, float s, unsigned long long* out) {
  for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x) {
    unsigned long long c = 0;
    for (int k = rowptr[r]; k < rowptr[r + 1]; ++k) { c += (col[k] > r && val[k] >= s); }
    if (c) { atomicAdd(out, c); }
  }
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s file.hgr s [reps]\n", argv[0]);
    return 1;
  }
  const Incidence h = readInput(argv[1]);
  const float s = std::stof(argv[2]);
  const int reps = argc > 3 ? std::stoi(argv[3]) : 3;
  const int n = h.n, m = h.m, nnz = static_cast<int>(h.eidx.size());

  int *dA_p, *dA_i, *dB_p, *dB_i;
  float *dA_v, *dB_v;
  CK(cudaMalloc(&dA_p, (m + 1) * sizeof(int)));
  CK(cudaMalloc(&dA_i, nnz * sizeof(int)));
  CK(cudaMalloc(&dA_v, nnz * sizeof(float)));
  CK(cudaMalloc(&dB_p, (n + 1) * sizeof(int)));
  CK(cudaMalloc(&dB_i, nnz * sizeof(int)));
  CK(cudaMalloc(&dB_v, nnz * sizeof(float)));
  std::vector<float> ones(nnz, 1.0f);
  CK(cudaMemcpy(dA_p, h.eptr.data(), (m + 1) * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dA_i, h.eidx.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dA_v, ones.data(), nnz * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dB_p, h.vptr.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dB_i, h.vidx.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dB_v, ones.data(), nnz * sizeof(float), cudaMemcpyHostToDevice));
  unsigned long long* dcount;
  CK(cudaMalloc(&dcount, sizeof(unsigned long long)));

  cusparseHandle_t handle;
  CK(cusparseCreate(&handle));
  std::vector<double> times;
  unsigned long long edges = 0;
  int64_t cnnz = 0;
  for (int r = 0; r < reps; ++r) {
    CK(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    cusparseSpMatDescr_t A, B, C;
    CK(cusparseCreateCsr(&A, m, n, nnz, dA_p, dA_i, dA_v, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    CK(cusparseCreateCsr(&B, n, m, nnz, dB_p, dB_i, dB_v, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    CK(cusparseCreateCsr(&C, m, m, 0, nullptr, nullptr, nullptr, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    cusparseSpGEMMDescr_t desc;
    CK(cusparseSpGEMM_createDescr(&desc));
    const float alpha = 1.0f, beta = 0.0f;
    const auto op = CUSPARSE_OPERATION_NON_TRANSPOSE;
    size_t b1 = 0, b2 = 0;
    void *w1 = nullptr, *w2 = nullptr;
    CK(cusparseSpGEMM_workEstimation(handle, op, op, &alpha, A, B, &beta, C, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, desc, &b1, nullptr));
    CK(cudaMalloc(&w1, b1));
    CK(cusparseSpGEMM_workEstimation(handle, op, op, &alpha, A, B, &beta, C, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, desc, &b1, w1));
    CK(cusparseSpGEMM_compute(handle, op, op, &alpha, A, B, &beta, C, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, desc, &b2, nullptr));
    if (cudaMalloc(&w2, b2) != cudaSuccess) {
      std::printf("spgemm s=%g result=OOM (compute buffer %.1f GB)\n", s, b2 / 1e9);
      return 0;
    }
    CK(cusparseSpGEMM_compute(handle, op, op, &alpha, A, B, &beta, C, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, desc, &b2, w2));
    int64_t rows, cols;
    CK(cusparseSpMatGetSize(C, &rows, &cols, &cnnz));
    int *dC_p, *dC_i;
    float* dC_v;
    CK(cudaMalloc(&dC_p, (m + 1) * sizeof(int)));
    if (cudaMalloc(&dC_i, cnnz * sizeof(int)) != cudaSuccess || cudaMalloc(&dC_v, cnnz * sizeof(float)) != cudaSuccess) {
      std::printf("spgemm s=%g result=OOM (C has %lld nonzeros)\n", s, static_cast<long long>(cnnz));
      return 0;
    }
    CK(cusparseCsrSetPointers(C, dC_p, dC_i, dC_v));
    CK(cusparseSpGEMM_copy(handle, op, op, &alpha, A, B, &beta, C, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, desc));
    CK(cudaMemset(dcount, 0, sizeof(unsigned long long)));
    countAbove<<<1024, 256>>>(dC_p, dC_i, dC_v, m, s, dcount);
    CK(cudaMemcpy(&edges, dcount, sizeof(edges), cudaMemcpyDeviceToHost));
    times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    cudaFree(w1);
    cudaFree(w2);
    cudaFree(dC_p);
    cudaFree(dC_i);
    cudaFree(dC_v);
    cusparseSpGEMM_destroyDescr(desc);
    cusparseDestroySpMat(A);
    cusparseDestroySpMat(B);
    cusparseDestroySpMat(C);
  }
  std::sort(times.begin(), times.end());
  std::printf("spgemm s=%g result=%llu C_nnz=%lld median_ms=%.3f\n", s, edges, static_cast<long long>(cnnz), times[times.size() / 2]);
  return 0;
}
