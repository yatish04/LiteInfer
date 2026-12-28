#ifndef LITEINFER_TESTS_CUDA_TEST_UTILS_CUH_
#define LITEINFER_TESTS_CUDA_TEST_UTILS_CUH_

// GPU-side test helpers. Pair with tests/test_utils.h for comparisons.

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#include "src/cuda_utils.cuh"

namespace liteinfer::test {

// Owns a device array of floats and frees it when it goes out of scope, so a
// failing EXPECT doesn't leak GPU memory. A size of 0 is allowed and holds a
// null pointer, which is how tests exercise the empty-input path.
//
//   DeviceBuffer a(host_a), out(n);
//   kernels::Add(a.get(), ..., out.get(), n);
//   std::vector<float> result = out.ToHost();
class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t n) : size_(n) {
    if (size_ > 0) CUDA_CHECK(cudaMalloc(&data_, size_ * sizeof(float)));
  }
  explicit DeviceBuffer(const std::vector<float>& host)
      : DeviceBuffer(host.size()) {
    CopyFrom(host);
  }
  ~DeviceBuffer() {
    if (data_ != nullptr) cudaFree(data_);
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  float* get() const { return data_; }
  std::size_t size() const { return size_; }

  void CopyFrom(const std::vector<float>& host) {
    if (host.size() != size_) {
      std::fprintf(stderr, "DeviceBuffer::CopyFrom: %zu host elements into %zu\n",
                   host.size(), size_);
      std::abort();
    }
    if (size_ > 0) {
      CUDA_CHECK(cudaMemcpy(data_, host.data(), size_ * sizeof(float),
                            cudaMemcpyHostToDevice));
    }
  }

  // Waits for all queued GPU work first, so kernel errors surface here rather
  // than in some later call.
  std::vector<float> ToHost() const {
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> host(size_);
    if (size_ > 0) {
      CUDA_CHECK(cudaMemcpy(host.data(), data_, size_ * sizeof(float),
                            cudaMemcpyDeviceToHost));
    }
    return host;
  }

 private:
  float* data_ = nullptr;
  std::size_t size_ = 0;
};

}  // namespace liteinfer::test

#endif  // LITEINFER_TESTS_CUDA_TEST_UTILS_CUH_
