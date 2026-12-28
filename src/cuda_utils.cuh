#pragma once

#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

// Aborts with a readable message if a CUDA call fails.
#define CUDA_CHECK(expr)                                                    \
  do {                                                                      \
    cudaError_t err__ = (expr);                                            \
    if (err__ != cudaSuccess) {                                            \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr,          \
                   __FILE__, __LINE__, cudaGetErrorString(err__));         \
      std::exit(EXIT_FAILURE);                                             \
    }                                                                       \
  } while (0)

namespace liteinfer {

// Number of blocks needed to cover `n` elements with `block` threads each.
// `n` must be positive: CUDA rejects a launch with zero blocks, so callers
// return early when there is no work.
inline int grid_for(int n, int block) { return (n + block - 1) / block; }

}  // namespace liteinfer
