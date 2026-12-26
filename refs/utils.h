#ifndef LITEINFER_REFS_UTILS_H_
#define LITEINFER_REFS_UTILS_H_

#ifdef __cplusplus
extern "C" {
#endif

// Reference (CPU, row-major) matrix multiply: C[m x n] = A[m x k] * B[k x n].
// C must be zero-initialized by the caller; results are accumulated in place.
// This is the correctness oracle for the CUDA matmul kernel in src/kernels.
void matrix_multiply(const float* A, const float* B, float* C, int m, int n,
                     int k);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LITEINFER_REFS_UTILS_H_
