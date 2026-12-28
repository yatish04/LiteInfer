# LiteInfer roadmap

LiteInfer is a learning project. The depth goes into **kernels, training, inference, and framework internals**. GPT-2 (124M) is the workload: it is small, well documented, and easy to check against Hugging Face. Model quality is not a goal. RL post-training, continual learning, and agentic workloads come at the end, as applications built on the engine.

Phases are ordered so each one builds on the last. A phase is done when its exit criteria pass as tests, not when the code compiles.

## How every piece gets built

1. **C reference** in `refs/`: plain, obviously correct, tested.
2. **Naive CUDA kernel**: one thread per output, no tricks. Tested against the reference with tolerances, never exact float equality.
3. **Optimized kernel**: one idea at a time (coalescing, shared memory, tiling, fusion). Each step is profiled, and the result goes in `Implementation.md`: what changed, what Nsight Compute showed, and how close it got to the roofline.

Phases 1–6 fit on a single T4 (free Colab, or about $0.60/hr on Modal). Phase 7 needs two GPUs.

---

## Phase 0: Foundations *(done)*

- [x] Bazel + rules_cuda build, gtest, compile_commands
- [x] `CUDA_CHECK`, the minimal `Tensor`, the elementwise Add kernel
- [x] C references: matmul, RL math (`refs/rl.h`)
- [x] GPU workflows: `scripts/modal_ci.py`, `notebooks/colab.ipynb`, `scripts/gpu_setup.sh`
- [x] Fix `grid_for(0)`, which launches zero blocks and aborts (`Add` returns early on empty input)
- [x] Shared test helpers: compare a device buffer to a host reference with abs/rel tolerance, and report the worst element (`tests/test_utils.h`, `tests/cuda_test_utils.cuh`)
- [x] First green run of `bazel test //tests/...` on a real GPU (Colab T4)

**Exit:** every existing test passes on a T4.

## Phase 1: Kernels I, the op library

| Op | Steps | What it teaches |
|---|---|---|
| Elementwise (add, scale, GELU) | naive → vectorized `float4` loads | thread hierarchy, grid-stride loops, memory-bound limits |
| Transpose | naive → shared-memory tile → padded tile | coalescing, bank conflicts |
| Reductions (sum, max) | atomics → shared-memory tree → warp shuffles | synchronization, warp-level primitives |
| Softmax (row-wise) | 3-pass → online (single pass, running max) | numerical stability, fusion of reductions |
| LayerNorm | two-pass → Welford one-pass | numerically stable statistics |
| Matmul | naive → shared-memory tiled → register-blocked (2D thread tiles) | data reuse, arithmetic intensity, occupancy |

- [ ] Each op passes its test against the C reference
- [ ] Roofline for each kernel on the T4: achieved bandwidth or FLOP/s versus the hardware peak
- [ ] Matmul measured against cuBLAS as a yardstick, to see how far you got and why, not to beat it

**Exit:** a small benchmark binary prints achieved GB/s or GFLOP/s for every op.

## Phase 2: Forward pass (inference v0)

- [ ] Weight converter: a Python script turns Hugging Face GPT-2 weights into LiteInfer's `.bin` format (run once, offline)
- [ ] Embedding lookup (token + position)
- [ ] Attention, naive: QKᵀ → causal mask → softmax → ×V, with heads as a batch dimension
- [ ] MLP: matmul + bias + GELU + matmul
- [ ] Block: LayerNorm → attention → residual → LayerNorm → MLP → residual
- [ ] Full 12-layer model + final LayerNorm + tied output projection
- [ ] Golden test: logits for fixed prompts match Hugging Face within tolerance, layer by layer
- [ ] Greedy decode without a KV cache (recompute everything each step); tokenize offline in Python for now

**Exit:** greedy output for a fixed prompt is token-for-token identical to Hugging Face.

## Phase 3: Training v0 (backward by hand)

- [ ] Backward kernel for every Phase 1–2 op, each checked against finite differences on the C reference
- [ ] Fused softmax + cross-entropy forward and backward
- [ ] AdamW: C reference → one kernel per tensor
- [ ] Token data loader: a memory-mapped file of token ids, random batches
- [ ] Training loop with the forward and backward calls wired by hand

**Exit:** (1) overfits a single batch to near-zero loss; (2) one training step from identical weights matches PyTorch's updated parameters within tolerance; (3) loss falls on a small text file.

## Phase 4: Framework internals

Backward was written by hand in Phase 3 on purpose. This phase automates it, so you see exactly what a framework does for you.

- [ ] Tensor with shape, strides, dtype, and device; views (slice, transpose, reshape) without copies; broadcasting
- [ ] Caching GPU allocator: size-bucketed free lists, so steady-state training calls `cudaMalloc` zero times; allocator stats
- [ ] Op dispatch: one op name mapped to CPU (the `refs/` code) and CUDA implementations
- [ ] Autograd: each op records itself on a tape, and `backward()` walks the tape in reverse
- [ ] Port the Phase 3 training loop onto autograd; results must match Phase 3 exactly

**Exit:** the training loop has no hand-written backward calls, and allocator stats show no `cudaMalloc` after step 1.

## Phase 5: Inference engine

- [ ] KV cache: prefill once, then decode one token at a time
- [ ] Sampling kernels: temperature, top-k, top-p
- [ ] Batched generation with padding masks
- [ ] CUDA Graphs for the decode step; measure the launch overhead saved
- [ ] Streams: overlap host↔device copies with compute
- [ ] Paged KV cache (fixed-size blocks plus a block table)
- [ ] Continuous batching: requests join and leave the batch between steps
- [ ] Optional: speculative decoding with a smaller GPT-2 as the draft
- [ ] Optional: a minimal HTTP endpoint
- [ ] Optional: from-scratch byte-level BPE tokenizer, replacing the offline Python step

**Exit:** a benchmark reports prefill throughput, decode tokens/s, and memory per sequence; decode is shown to be memory-bound on the roofline.

## Phase 6: Performance and optimizers on one GPU

**Kernels**
- [ ] Fused bias + GELU, fused residual + LayerNorm
- [ ] Flash-attention-style fused attention (tiled, online softmax, no N×N matrix in memory)
- [ ] Tensor Core matmul with WMMA
- [ ] FP16 inference

**Training at scale on one GPU**
- [ ] Mixed-precision training: FP16 compute, FP32 master weights, dynamic loss scaling
- [ ] Fused multi-tensor AdamW (one launch for all parameters); predict its speed from bytes moved per parameter
- [ ] Global-norm gradient clipping as a cross-tensor reduction
- [ ] Gradient accumulation; activation checkpointing (trade recompute for memory)
- [ ] Memory-light optimizer state: block-wise 8-bit Adam states, Adafactor's factored second moment
- [ ] Learning-rate schedules, checkpoint save/resume
- [ ] INT8 / INT4 weight-only quantized inference

**Exit:** a before/after table in `Implementation.md` for step time and peak memory, with each row tied to one change.

## Phase 7: Multi-GPU

- [ ] NCCL basics: all-reduce, reduce-scatter, all-gather; measure bandwidth
- [ ] Data parallel: bucketed gradient all-reduce overlapped with backward
- [ ] ZeRO stage 1 (shard optimizer state) → stage 2 (shard gradients) → stage 3 (shard parameters)
- [ ] Tensor parallelism for attention and MLP
- [ ] Optional: pipeline parallelism with micro-batches
- [ ] Optional: matrix optimizers as systems problems: Muon (Newton–Schulz matmuls, whole-matrix updates versus sharding), Shampoo / SOAP (preconditioner cost and refresh interval)

**Exit:** 2-GPU training matches 1-GPU loss curves; a table shows memory per GPU for each ZeRO stage.

## Phase 8: Applications on the engine *(later)*

These reuse everything above. They are where the engine gets exercised, not where the depth goes.

**LoRA**
- [ ] Adapter matmuls on frozen base weights; LoRA / QLoRA fine-tuning
- [ ] Several adapters served in one batch

**RL post-training** *(where train and serve meet: the same model generates, is scored, and is updated, with no weight sync)*
- [x] CPU references: log-probs + backward, REINFORCE / GRPO advantages, PPO-clip loss, k3 KL penalty, GRPO on a toy bandit (`refs/rl.h`)
- [ ] Rollout path: batched sampling that returns per-token logprobs and a response mask
- [ ] CUDA kernels: log-softmax + gather (fwd/bwd), masked PPO-clip + KL loss
- [ ] Checkable rewards on synthetic tasks (addition, reversal, sorting); briefly pretrain, then RL
- [ ] GRPO end-to-end on the GPU with a frozen reference model
- [ ] PPO with a value head + GAE
- [ ] Reward model (GPT-2 with a scalar head) and DPO from preference pairs
- [ ] Split rollout and training across GPUs

**Continual learning** *(keep learning after deployment without forgetting: serve base + LoRA v<sub>N</sub>, collect prompts and rewards, train v<sub>N+1</sub>, hot-swap, repeat)*
- [ ] CPU reference: a bandit whose reward probabilities shift mid-run; compare how `kl_beta` and replay trade stability against plasticity
- [ ] Evaluation harness: train on tasks one after another, re-test every task after each; report average accuracy, forgetting, and forward transfer
- [ ] Sequential toy tasks on GPT-2 (addition → reversal → sorting); compare full fine-tuning, LoRA, replay buffer, and KL anchor
- [ ] EWC (elastic weight consolidation) as a paper-to-code exercise
- [ ] One adapter per task, with routing at serve time
- [ ] Live loop: server and trainer running together, versioned adapters, hot-swap without restart
- [ ] Staleness: rollouts from adapter v<sub>N</sub> trained at v<sub>N+k</sub>, corrected by the PPO ratio against `logp_old`

**Agentic inference and training** *(the model calls tools in a loop; the systems problems are long-lived sessions, pauses, and branching)*

Inference:
- [ ] Toy agent environment: a calculator tool called through special tokens, and a host-side loop that runs the tool and feeds the result back
- [ ] Stop and resume: pause decoding at a tool call, keep the session's KV cache, append the tool result, and continue without re-prefilling
- [ ] Prefix caching across turns and sessions: share KV blocks for a common system prompt (block hashing or a radix tree over the paged cache)
- [ ] Parking sessions while tools run: keep, evict, or offload a waiting session's KV cache to host memory; measure the memory versus latency trade-off
- [ ] Forking: branch one session into several (parallel tool calls, best-of-n) with copy-on-write KV blocks
- [ ] Constrained decoding: mask logits so tool calls are always well-formed (a small grammar or JSON-schema state machine, plus a mask kernel)
- [ ] Scheduler for agent workloads: many short decode bursts separated by tool waits

Training:
- [ ] Multi-turn supervised fine-tuning on generated tool-use traces
- [ ] Multi-turn rollouts: trajectories that interleave model tokens and tool outputs
- [ ] Loss masks that train only on model-generated tokens, never on tool output
- [ ] Trajectory-level rewards and credit assignment across turns (GRPO over whole episodes)
- [ ] Asynchronous rollouts: episodes of very different lengths; keep the GPU busy despite stragglers, and correct for staleness with the PPO ratio

**Exit:** GPT-2 trained to call the calculator beats GPT-2 alone on arithmetic, and multi-turn sessions resume without re-prefilling (measured).

**Other architectures** *(only when they force new systems work)*
- [ ] Mixture-of-Experts: token routing, grouped expert matmuls, expert parallelism
- [ ] Llama-style blocks on the same kernels: RoPE, RMSNorm, SwiGLU; grouped-query attention changes the KV cache layout; a large vocabulary forces chunked logits
- [ ] Other attention variants (e.g. ALiBi)

---

## Order at a glance

```
0 Foundations ─► 1 Kernels ─► 2 Forward ─► 3 Training ─► 4 Framework ─► 5 Inference ─► 6 Performance ─► 7 Multi-GPU ─► 8 Applications
```

Phases 4 and 5 can be swapped if serving is more interesting at that point than autograd. Both depend only on Phases 1–3.
