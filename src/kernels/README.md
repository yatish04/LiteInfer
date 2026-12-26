# kernels

General-purpose CUDA kernels: the op library everything else is built from. A kernel here knows nothing about models, optimizers, or engines; it takes device pointers and sizes.

Each kernel follows the same path (see [ROADMAP.md](../../ROADMAP.md)): a C reference in `refs/`, a naive kernel, then optimized versions, one idea at a time. Every version is tested against the reference in `tests/` with tolerances, and the profiling notes go in `Implementation.md`.

| File | Kernels | Phase |
|---|---|---|
| `elementwise.cu` | add (done); scale, GELU, bias-add; `float4` vectorized | 1 |
| `transpose.cu` | naive → shared-memory tile → padded tile | 1 |
| `reduce.cu` | sum, max: atomics → shared-memory tree → warp shuffles | 1 |
| `softmax.cu` | 3-pass → online single-pass | 1 |
| `layernorm.cu` | two-pass → Welford | 1 |
| `matmul.cu` | naive → shared-memory tiled → register-blocked; later Tensor Core (WMMA) | 1, 6 |
| `attention.cu` | naive QKᵀ → mask → softmax → ×V; later flash-style fused | 2, 6 |
| `sampling.cu` | temperature, top-k, top-p | 5 |

Backward kernels (Phase 3) live next to their forward kernels.
