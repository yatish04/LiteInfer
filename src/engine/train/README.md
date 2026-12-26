# engine/train

The training engine: everything that turns kernels and an optimizer into a training run.

| Piece | Phase |
|---|---|
| Token data loader (memory-mapped token ids, random batches) | 3 |
| Training loop: forward, loss, backward wired by hand | 3 |
| The same loop on autograd (`backward()` walks a tape) | 4 |
| Gradient accumulation, activation checkpointing | 6 |
| Checkpoint save / resume | 6 |
| Data-parallel training (bucketed all-reduce overlapped with backward) | 7 |

Exit test for Phase 3: overfit one batch, and match PyTorch's updated parameters after one step.
