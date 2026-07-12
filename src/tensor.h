#pragma once

#include <cstddef>

namespace liteinfer {

// Minimal device-tensor view: a raw device pointer plus an element count.
// Shape/stride metadata can grow here as the engine does.
struct Tensor {
  float* data = nullptr;  // device pointer
  std::size_t size = 0;   // number of float elements
};

}  // namespace liteinfer
