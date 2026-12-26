# optimizers

Optimizer steps and the kernels specific to them. They read parameters, gradients, and optimizer state, and update them in place. These kernels are limited by memory bandwidth, not math, so each one gets a bytes-moved-per-parameter estimate before it is measured.

| Piece | Phase |
|---|---|
| SGD, AdamW: C reference → one kernel per tensor | 3 |
| Fused multi-tensor AdamW (one launch for all parameters) | 6 |
| Global-norm gradient clipping (cross-tensor reduction) | 6 |
| Mixed-precision step: FP32 master weights, dynamic loss scaling | 6 |
| Block-wise 8-bit Adam state; Adafactor's factored second moment | 6 |
| ZeRO stages 1 → 3: sharded optimizer state, gradients, parameters | 7 |
| Optional: Muon (Newton–Schulz), Shampoo / SOAP | 7 |

Learning-rate schedules sit here too. The C references go in `refs/`, tests in `tests/`.
