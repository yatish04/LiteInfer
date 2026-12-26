#include <cstdio>
#include <vector>

#include "src/cuda_utils.cuh"
#include "src/kernels/elementwise.cuh"

// Placeholder entrypoint. Real subcommands (train / generate) land here as the
// engine grows; for now this smoke-tests the toolchain and the kernels library.
int main(int argc, char** argv) {
  constexpr int kN = 8;
  std::vector<float> host_a(kN, 1.0f), host_b(kN, 2.0f), host_out(kN, 0.0f);

  float *da = nullptr, *db = nullptr, *dout = nullptr;
  CUDA_CHECK(cudaMalloc(&da, kN * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&db, kN * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dout, kN * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(da, host_a.data(), kN * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, host_b.data(), kN * sizeof(float), cudaMemcpyHostToDevice));

  liteinfer::kernels::Add(da, db, dout, kN);
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaMemcpy(host_out.data(), dout, kN * sizeof(float), cudaMemcpyDeviceToHost));

  std::printf("LiteInfer: 1 + 2 = %.1f (x%d)\n", host_out[0], kN);

  CUDA_CHECK(cudaFree(da));
  CUDA_CHECK(cudaFree(db));
  CUDA_CHECK(cudaFree(dout));
  return 0;
}
