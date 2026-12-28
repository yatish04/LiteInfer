#ifndef LITEINFER_REFS_ELEMENTWISE_H_
#define LITEINFER_REFS_ELEMENTWISE_H_

// CPU references for the elementwise kernels in src/kernels/elementwise.cu.
// Phase 1 adds scale, GELU, and bias-add here alongside add.

#ifdef __cplusplus
extern "C" {
#endif

// out[i] = a[i] + b[i] for i in [0, n). `out` may alias `a` or `b`.
void add_ref(const float* a, const float* b, float* out, int n);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LITEINFER_REFS_ELEMENTWISE_H_
