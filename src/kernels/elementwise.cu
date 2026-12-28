#include "src/kernels/elementwise.cuh"

#include "src/cuda_utils.cuh"

namespace liteinfer::kernels {
namespace {

__global__ void AddKernel(const float* a, const float* b, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}

}  // namespace

void Add(const float* a, const float* b, float* out, int n) {
  if (n == 0) return;  // nothing to do, and a zero-block launch is a CUDA error
  constexpr int kBlock = 256;
  AddKernel<<<grid_for(n, kBlock), kBlock>>>(a, b, out, n);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace liteinfer::kernels
