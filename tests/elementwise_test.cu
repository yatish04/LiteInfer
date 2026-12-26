#include <vector>

#include <gtest/gtest.h>

#include "src/cuda_utils.cuh"
#include "src/kernels/elementwise.cuh"

namespace {

TEST(Elementwise, AddMatchesReference) {
  constexpr int kN = 5;
  const std::vector<float> a = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
  const std::vector<float> b = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f};
  std::vector<float> out(kN, 0.0f);

  float *da = nullptr, *db = nullptr, *dout = nullptr;
  CUDA_CHECK(cudaMalloc(&da, kN * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&db, kN * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dout, kN * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(da, a.data(), kN * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, b.data(), kN * sizeof(float), cudaMemcpyHostToDevice));

  liteinfer::kernels::Add(da, db, dout, kN);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(out.data(), dout, kN * sizeof(float), cudaMemcpyDeviceToHost));

  for (int i = 0; i < kN; ++i) {
    EXPECT_NEAR(out[i], a[i] + b[i], 1e-4f);
  }

  CUDA_CHECK(cudaFree(da));
  CUDA_CHECK(cudaFree(db));
  CUDA_CHECK(cudaFree(dout));
}

}  // namespace
