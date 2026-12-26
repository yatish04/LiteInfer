#pragma once

namespace liteinfer::kernels {

// out[i] = a[i] + b[i], for i in [0, n). All pointers are device memory.
void Add(const float* a, const float* b, float* out, int n);

}  // namespace liteinfer::kernels
