<div align="center">

# ⚡ LiteInfer

**Train and serve GPT-2 from a single, hackable CUDA codebase.**

*One repo. No heavy framework dependencies. Kernels you can actually read.*

`training` · `inference` · `pure C++/CUDA` · `FP32 → FP16` · `KV cache`

</div>

---

LiteInfer is a lightweight GPT-2 engine that does the whole loop — **tokenize, train, and generate** — in one compact CUDA repository you can read end to end in an afternoon. No autograd megaframework, no ten-layer abstraction stack between you and the GPU. Every matmul, every softmax, every gradient is a kernel in this repo that you can open, understand, and change.

Most stacks make you choose: a giant training framework *or* a separate inference runtime, glued together with format converters. LiteInfer keeps both sides in the same small codebase with the same tensors and the same kernels, so a model you train is a model you serve — no export step, no second toolchain.

Everything is **built from scratch on purpose.** Not to reinvent — but because a foundation you wrote yourself is a foundation you can extend anywhere. Advanced techniques like fused attention, mixture-of-experts, rotary embeddings, quantization, or parameter-efficient fine-tuning aren't bolt-ons fighting a framework's abstractions here; they're direct edits to code you already own. LiteInfer starts deliberately minimal — one transformer block — and is structured so each of those becomes a natural next step rather than a rewrite.

> **Status:** early and under active development. See the [roadmap](#roadmap) for what's implemented today versus planned. Contributions welcome.

---

## Vision

LiteInfer is a bet on a simple idea: **the best way to reach the frontier is to own every layer of the path there.**

Most people building with transformers stand on top of frameworks so deep that the interesting parts — how attention is actually computed, how a gradient really flows, what a KV cache is doing in memory — are sealed away. LiteInfer takes the opposite stance. It starts from the smallest thing that works, a single transformer block written by hand in CUDA, and grows outward into a complete engine that both **trains and serves**, without ever hiding the machinery.

The long-term goal is a single, cohesive codebase that carries a model through its entire lifecycle — tokenize, train, checkpoint, generate — and that keeps reaching toward advanced techniques the field is still actively exploring: fused and flash-style attention, mixture-of-experts, modern positional schemes, quantization, parameter-efficient fine-tuning, speculative decoding, and multi-GPU parallelism. Not as a museum of features, but as capabilities you can read, verify, and change, because you wrote the foundation they stand on.

Three commitments hold as the project grows:

- **Own the whole stack.** From the matmul to the sampler, it's all in this repo, from scratch, on purpose.
- **Stay readable as it scales.** Every advanced concept must land as code a person can still follow — small modules, clear kernels, a reference beside each one.
- **Minimal today, frontier tomorrow.** Start with one block that works and is correct; extend toward the state of the art one verifiable step at a time.

LiteInfer isn't trying to replace the big frameworks. It's building the thing they don't offer: a foundation small enough to understand completely and open enough to take anywhere.

---

## Why LiteInfer

- **Unified train + serve.** The same kernels power both paths. Train a block, generate from it, no conversion.
- **Readable to the metal.** Every operation is a hand-written CUDA kernel with a plain C reference beside it. If you want to know exactly how attention is computed on a GPU, you can just read it.
- **Dependency-light.** Core needs only the CUDA Toolkit and a C++17 compiler. Python is used only for reference checks and the tokenizer, not at runtime.
- **Hackable by design.** Swap in your own matmul strategy, fuse a kernel, change the sampler — the surface area is small enough that a single change is a single file.
- **Correctness you can trust.** Every kernel ships with a reference implementation and a diff harness. Nothing is "probably right."
- **Built from scratch to be extended.** Because you own every layer, advanced concepts — MoE, flash attention, RoPE, quantization, LoRA — are edits, not battles with someone else's abstractions. LiteInfer starts at one block and is structured so these are next steps, not rewrites.

---

## Learning goals

LiteInfer is a personal learning project. The point is to understand what happens underneath an LLM (how a matmul uses the GPU, how gradients flow back through a transformer, what a KV cache holds, how RL post-training turns generated text into a better policy), not to compete with production engines. Every piece is built the same way:

1. **Write a plain C reference.** Small and obvious, with no tricks, so it can be checked by hand. References live in `refs/`.
2. **Test it.** Use known values, edge cases, and finite-difference checks for every gradient. A reference has to be trustworthy before anything is compared against it.
3. **Write the CUDA version** and test it against the reference on small, seeded inputs.
4. **Only then make it faster.** Keep the slow version, measure both, and write down *why* the fast one is faster in [`Implementation.md`](Implementation.md), for example with a roofline estimate or a profiler run.

### What exists today

| Area | What's there |
|---|---|
| CPU references | Matrix multiply (`refs/utils.h`); RL math (`refs/rl.h`): log-probs and their backward pass, REINFORCE and GRPO advantages, PPO-clip loss, KL penalty, and GRPO on a toy bandit |
| Tests | `tests/matmul_test.cc`, `tests/rl_test.cc` (19 tests, including finite-difference gradient checks), `tests/elementwise_test.cu` |
| CUDA | `CUDA_CHECK`, a launch helper, a minimal tensor type, and one elementwise add kernel (not yet built on a GPU) |
| Build and GPU access | Bazel; one-command GPU runs on Modal; a Colab notebook with a fast edit-and-rerun loop (see [Running on a GPU](#running-on-a-gpu)) |

Not built yet: the transformer block, training, generation, and the `liteinfer` CLI, so those Quickstart steps are marked as planned. What runs today, on any machine:

```bash
bazel test //tests:matmul_test //tests:rl_test   # reference tests
bazel run //refs:rl_demo                         # watch GRPO learn a 4-armed bandit
```

---

## Quickstart

```bash
# 1. Build and test (works today)
git clone https://github.com/yatish04/LiteInfer && cd LiteInfer
bazel test //tests:matmul_test //tests:rl_test     # C references: any machine, macOS included
scripts/gpu_setup.sh && bazel test //tests/...      # everything: Linux + NVIDIA GPU

# 2. Train on a plain text file (planned: Phase 3)
bazel run //src:liteinfer -- train \
    --data data/input.txt \
    --steps 2000 \
    --lr 3e-4 \
    --out checkpoints/model.bin

# 3. Generate (planned: Phase 5)
bazel run //src:liteinfer -- generate \
    --ckpt checkpoints/model.bin \
    --prompt "To be, or not to be" \
    --max-tokens 100 \
    --temperature 0.8 --top-k 40
```

Prerequisites: [Bazelisk](https://github.com/bazelbuild/bazelisk) installed as `bazel` (it fetches the Bazel version pinned in `.bazelversion`; `brew install bazelisk` on macOS, and `scripts/gpu_setup.sh` installs it on Linux) and a C++17 compiler. The CUDA code also needs an NVIDIA GPU and the CUDA Toolkit (`nvcc`, `nvidia-smi`); no GPU of your own is fine, see [Running on a GPU](#running-on-a-gpu). Python 3.10+ with `torch`, `transformers`, and `tiktoken` comes in at Phase 2, for converting GPT-2 weights, producing reference logits, and tokenizing.

> A freshly trained single-block model produces rough output by design — LiteInfer's early milestone is a *correct* end-to-end pipeline, with depth and quality added along the roadmap.

---

## Running on a GPU

The CUDA code needs an NVIDIA GPU. The CPU references and their tests build anywhere, macOS included: `bazel test //tests:matmul_test //tests:rl_test`.

**One command, on Modal (billed per second):**

```bash
uv tool install modal && modal setup          # once: installs the CLI, signs in via the browser
modal run scripts/modal_ci.py                 # all tests + demos on a T4
modal run scripts/modal_ci.py --gpu L4        # pick another GPU
modal run scripts/modal_ci.py --bazel "test //tests:rl_test"
```

It uploads your working copy as it is (no commit or push needed), builds with Bazel on the GPU machine, streams the output, and exits non-zero if anything fails. Bazel's caches persist between runs in a Modal Volume.

**Free, by hand, on Google Colab:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yatish04/LiteInfer/blob/main/notebooks/colab.ipynb) then *Runtime → Run all*. To iterate, edit locally and run `scripts/colab_sync.sh`: it pushes your working copy, uncommitted changes included, to a `colab-wip` branch without touching your own branch. Then re-run the notebook's *Get the code* and *Iterate* cells. Bazel stays warm for the whole session, so rebuilds take seconds. *Iterate* can also run a test under `compute-sanitizer` to catch memory errors in kernels.

**Any Linux machine with a GPU:** `scripts/gpu_setup.sh && bazel test //tests/...`

All three use `scripts/gpu_setup.sh`, which installs Bazel, finds the CUDA Toolkit, and builds device code for the GPU it finds.

---

## How it works

LiteInfer implements the GPT-2 architecture directly. A model is an embedding step, a stack of identical **transformer blocks**, a final normalization, and a projection to vocabulary logits. The block is the heart of the system, and LiteInfer builds it from first principles.

Each block uses **pre-LayerNorm** (normalization before each sublayer):

```
x ──► LayerNorm ──► Multi-Head Attention ──► (+) ──► LayerNorm ──► MLP ──► (+) ──► out
│                                            ▲                              ▲
└──────────────── residual ──────────────────┘        └──── residual ──────┘
```

The two `(+)` are **residual connections** — the block adds its update onto the input rather than replacing it, which is what lets gradients flow through deep stacks.

**Attention**, the core mechanism, runs in seven steps:

1. Project `x` into **Q**, **K**, **V** via a (fused) linear projection.
2. Split each into `n_head` independent **heads**.
3. Score = `Q · Kᵀ / √(head_dim)` — the scaling keeps softmax from saturating.
4. Apply a **causal mask** so token *i* attends only to tokens `≤ i` (upper triangle set to `-∞`).
5. **Softmax** the scores into weights that sum to 1.
6. Multiply weights by **V** — each token's output is a weighted blend of what it attended to.
7. Recombine heads and pass through an output projection.

**MLP** is the second sublayer: `Linear (d → 4d) → GELU → Linear (4d → d)`. LiteInfer uses **GELU** (the tanh approximation GPT-2 uses), so real GPT-2 weights load and match.

At inference, generation is autoregressive — run the forward pass, take the last position's logits, sample the next token, append, repeat — and a **KV cache** stores the keys and values of past tokens so each new step computes attention only for the new one instead of recomputing the whole sequence.

---

## Under the hood

The compute layer is a small set of hand-written CUDA kernels, each with a C reference under `refs/`:

| Module | What's in it |
|--------|---------|
| `kernels/matmul` | naive → shared-memory tiled → register-blocked → Tensor Core |
| `kernels/elementwise` | GELU, ReLU, bias-add, residual-add, scale |
| `kernels/reduce`, `softmax`, `layernorm` | numerically-stable softmax, LayerNorm (warp-shuffle reductions) |
| `optimizers/` | SGD, AdamW → fused multi-tensor AdamW, gradient clipping, 8-bit state, ZeRO |
| `engine/train/` | data loader, training loop, checkpointing, data parallel |
| `engine/infer/` | generation loop, KV cache, sampling, batching, scheduler |
| `layers/` *(planned)* | linear (fwd/bwd), multi-head attention, the full block |
| `rl/` *(planned)* | rollouts with per-token logprobs, rewards, GRPO/PPO advantages, clipped policy loss + KL |

```
liteinfer/
├── src/
│   ├── cuda_utils.cuh     # CUDA_CHECK, launch helpers
│   ├── tensor.h           # shape + device pointer
│   ├── kernels/           # the op library: elementwise, reduce, softmax, matmul, attention
│   ├── optimizers/        # AdamW, clipping, mixed-precision step, sharded state
│   ├── engine/
│   │   ├── train/         # data loader, training loop, checkpoints
│   │   └── infer/         # generation loop, KV cache, sampling, scheduler
│   ├── layers/            # (planned) linear, attention, block
│   └── rl/                # (planned) rollout, reward, advantage, policy loss
├── refs/                  # C references (the correctness oracle)
└── tests/                 # fixed-input cases + expected outputs
```

**Correctness model.** Every kernel is checked against its reference on small, seeded inputs (tolerance ~1e-4 for FP32); backward passes are gradient-checked against finite differences. A key validation milestone is loading real GPT-2 weights and matching the reference logits exactly — when that passes, the whole ops layer is proven correct at once.

---

## Roadmap

LiteInfer is built in phases. Each one ends with exit criteria that pass as tests, and each piece goes C reference → naive kernel → optimized kernel. The full checklist is in **[ROADMAP.md](ROADMAP.md)**.

*Focus: the depth goes into kernels, training, inference, and framework internals. The model (GPT-2) is the workload; RL post-training, continual learning, and agentic workloads are later applications built on the engine.*

| Phase | What gets built | Status |
|---|---|---|
| 0. Foundations | Bazel + CUDA build, test helpers, C references, GPU workflows | mostly done |
| 1. Kernels | elementwise, transpose, reductions, softmax, LayerNorm, matmul (naive → tiled → register-blocked), roofline for each | not started |
| 2. Forward pass | weight converter, attention, MLP, full GPT-2; greedy output matches Hugging Face token for token | not started |
| 3. Training | backward kernels by hand, fused softmax + cross-entropy, AdamW, data loader; one step matches PyTorch | not started |
| 4. Framework internals | strided tensors and views, caching allocator, op dispatch, autograd | not started |
| 5. Inference engine | KV cache, sampling, CUDA Graphs, streams, paged KV cache, continuous batching | not started |
| 6. Performance | fused and flash-style attention, Tensor Cores, mixed precision, fused AdamW, 8-bit optimizer state, quantization | not started |
| 7. Multi-GPU | NCCL, data parallel, ZeRO 1 → 3, tensor parallel | not started |
| 8. Applications | LoRA, RL post-training (C references done), continual learning, agentic inference and training, other architectures | later |

---

## Design philosophy

LiteInfer optimizes for **understandability per line**. A contributor should be able to trace any number — a logit, a gradient, a generated token — back through readable kernels to its source. Three rules keep it that way:

1. **Every kernel has a reference and keeps it.** The `refs/` suite is the source of truth, not a nice-to-have.
2. **Correctness before performance.** A slow correct kernel ships first; the fast one must still pass the same test.
3. **One concept per module.** Small surface area is the feature. When something is unclear, the fix is to make it smaller, not to add a layer.

---

## Extending LiteInfer

The from-scratch design isn't a starting point you outgrow — it's the reason the hard stuff stays reachable. Because there's no framework between you and the kernels, extending LiteInfer means editing code you already understand:

- **A new attention variant** (RoPE, GQA, ALiBi) is a change to `layers/attention.cu` and its reference — not a subclass fighting a base class's assumptions.
- **A new architecture** (Llama-style with RMSNorm + SwiGLU) reuses the same matmul, reduction, and sampling kernels; you swap the block, not the engine.
- **Quantization or LoRA** slots into the linear layer, where the weights already live, because you control the weight format end to end.
- **A fused or flash-style kernel** drops in behind the same op interface, validated against the naive reference that's already there.

Every extension follows one rule: it ships with a reference implementation and passes the diff/gradient-check harness. That's what keeps "advanced" from meaning "unverifiable." Phases 6–8 of the [roadmap](ROADMAP.md) are exactly this list of natural next steps — the foundation is built so they're additions, not rewrites.

This is also what makes LiteInfer a good place to *learn* GPU deep-learning internals — but the readability is a design goal in its own right, not a disclaimer.

---

## Prior art & how LiteInfer differs

LiteInfer stands on the shoulders of some excellent projects, and it's worth being clear about where it sits:

- **[llm.c](https://github.com/karpathy/llm.c)** — a superb from-scratch GPT-2 *training* implementation in C/CUDA. LiteInfer shares its spirit but folds **inference and serving** (sampling, KV cache) into the same repo and tensors, so training and generation aren't separate concerns.
- **[llama.cpp](https://github.com/ggerganov/llama.cpp)** — a highly optimized *inference* runtime. LiteInfer trades raw breadth and optimization for a much smaller, GPT-2-focused codebase that also *trains*, and that stays readable rather than maximally tuned.
- **PyTorch / nanoGPT** — great for the high-level model, but the compute is hidden behind the framework. LiteInfer exposes it: the kernels are the repo.

LiteInfer's niche: **one small CUDA codebase that both trains and serves GPT-2, readable end to end.** If you want maximum throughput on many architectures, use the projects above. If you want to own the whole loop in code you can read and change, use LiteInfer.

---

## Contributing

Contributions are welcome — new kernels, fused paths, precision modes, or references. The bar is simple: anything you add must come with a reference implementation and pass the diff/gradient-check harness. Keep modules small and one-concept. Open an issue to discuss a direction before a large PR.

---

## Resources

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) — reference by section as needed.
- *nanoGPT* for the clean PyTorch mental model of GPT-2; *llm.c* for a from-scratch C/CUDA training reference.
- "Attention Is All You Need" and the GPT-2 paper for the architecture.
- [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): compute-bound vs. memory-bound, the lens for every "why is this faster" note.
- [Proximal Policy Optimization](https://arxiv.org/abs/1707.06347) and [DeepSeekMath](https://arxiv.org/abs/2402.03300) (which introduced GRPO): the RL objectives in `refs/rl.h`.
- [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html): where the k3 KL estimator comes from.
- [LoRA](https://arxiv.org/abs/2106.09685), [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/), and [The dynamics of Multi-LoRA RL Inference at Scale](https://labs.baseten.co/081): LoRA, and how it's served for many RL runs at once.

## License

MIT. See [LICENSE](LICENSE).