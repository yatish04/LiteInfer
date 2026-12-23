<div align="center">

# ⚡ LiteInfer

**Learning how LLMs train, generate, and improve with RL by building GPT-2 from scratch in C++/CUDA.**

*Every kernel hand-written, every kernel checked against a plain reference, every step written down.*

`training` · `inference` · `RL post-training` · `C++/CUDA` · `learning project`

</div>

---

LiteInfer is a personal learning project. The aim is to understand, from first principles, what happens underneath an LLM: how a matmul uses the GPU, how attention and LayerNorm are computed, how gradients flow back through a transformer, what a KV cache holds, and how RL post-training (GRPO, PPO) turns generated text into a better policy.

The aim is not speed or features. Wherever a library would hide the interesting part, LiteInfer writes it out by hand, as small, readable code with a reference implementation beside it. The plan is to grow from one transformer block into a full train → generate → RL loop, one tested concept at a time.

> **Status:** early. The CPU references and their tests are in place. The CUDA side is scaffolding that hasn't been built on a GPU yet. See [What exists today](#what-exists-today) and the [roadmap](#roadmap).

---

## How each piece gets built

Every concept goes through the same four steps:

1. **Write a plain C reference.** Small and obvious, with no tricks, so it can be checked by hand. References live in `refs/`.
2. **Test it.** Use known values, edge cases, and finite-difference checks for every gradient. A reference has to be trustworthy before anything is compared against it.
3. **Write the CUDA version** and test it against the reference on small, seeded inputs.
4. **Only then make it faster.** Keep the slow version, measure both, and write down *why* the fast one is faster in [`Implementation.md`](Implementation.md), for example with a roofline estimate or a profiler run.

Three rules hold throughout:

- **Every kernel keeps its reference.** `refs/` is the source of truth.
- **Correct before fast.** A faster kernel must pass the same test as the slow one.
- **One concept per module.** If something is hard to follow, the fix is to make it smaller.

---

## What exists today

| Area | What's there |
|---|---|
| CPU references | Matrix multiply (`refs/utils.h`); RL math (`refs/rl.h`): log-probs and their backward pass, REINFORCE and GRPO advantages, PPO-clip loss, KL penalty, and GRPO on a toy bandit |
| Tests | `tests/matmul_test.cc`, `tests/rl_test.cc` (19 tests, including finite-difference gradient checks), `tests/elementwise_test.cu` |
| CUDA | `CUDA_CHECK`, a launch helper, a minimal tensor type, and one elementwise add kernel (not yet built on a GPU) |
| Build and GPU access | Bazel; one-command GPU runs on Modal; a Colab notebook with a fast edit-and-rerun loop |

Not built yet: the transformer block, training, generation, and the `liteinfer` CLI.

---

## Try it

The CPU references build and run anywhere, macOS included:

```bash
bazel test //tests:matmul_test //tests:rl_test   # reference tests
bazel run //refs:rl_demo                         # watch GRPO learn a 4-armed bandit
```

`rl_demo` prints the policy moving from uniform to about 98% on the best arm. It's the whole GRPO step (sample, score, group advantages, clipped update) at the smallest possible scale.

Where it's headed (planned, not implemented yet):

```bash
liteinfer train    --data data/input.txt --steps 2000 --out checkpoints/model.bin
liteinfer generate --ckpt checkpoints/model.bin --prompt "To be, or not to be" --max-tokens 100
```

Prerequisites: [Bazel](https://bazel.build) (via [bazelisk](https://github.com/bazelbuild/bazelisk)) and a C/C++17 compiler. For the CUDA code, an NVIDIA GPU with the CUDA Toolkit; the next section covers getting one.

---

## Running on a GPU

The CUDA code needs an NVIDIA GPU. Three ways to get one:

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

## How GPT-2 works

LiteInfer implements the GPT-2 architecture directly. A model is an embedding step, a stack of identical **transformer blocks**, a final normalization, and a projection to vocabulary logits. The block is the heart of it.

Each block uses **pre-LayerNorm** (normalization before each sublayer):

```
x ──► LayerNorm ──► Multi-Head Attention ──► (+) ──► LayerNorm ──► MLP ──► (+) ──► out
│                                            ▲                              ▲
└──────────────── residual ──────────────────┘        └──── residual ──────┘
```

The two `(+)` are **residual connections**: the block adds its update onto the input rather than replacing it, which is what lets gradients flow through deep stacks.

**Attention** runs in seven steps:

1. Project `x` into **Q**, **K**, **V** via a (fused) linear projection.
2. Split each into `n_head` independent **heads**.
3. Score = `Q · Kᵀ / √(head_dim)`. The scaling keeps softmax from saturating.
4. Apply a **causal mask** so token *i* attends only to tokens `≤ i` (upper triangle set to `-∞`).
5. **Softmax** the scores into weights that sum to 1.
6. Multiply the weights by **V**: each token's output is a weighted blend of what it attended to.
7. Recombine the heads and pass them through an output projection.

**MLP** is the second sublayer: `Linear (d → 4d) → GELU → Linear (4d → d)`, with the tanh approximation of GELU that GPT-2 uses, so real GPT-2 weights can be loaded and checked.

**Generation** is autoregressive: run the forward pass, take the last position's logits, sample the next token, append it, and repeat. A **KV cache** stores the keys and values of past tokens, so each new step computes attention only for the new token instead of recomputing the whole sequence.

**RL post-training** closes the loop. The model generates responses, a reward function scores them, and GRPO or PPO turns those scores into a gradient on the same weights. With training and generation in one codebase, the model that generates is the model that gets updated.

---

## Layout

Modules marked *planned* don't exist yet; the layout shows where each concept will live.

| Module | Contents |
|--------|---------|
| `ops/elementwise` | add today; GELU, bias-add, residual-add, scale planned |
| `ops/matmul` | *planned:* naive → shared-memory tiled → Tensor Core |
| `ops/reduce` | *planned:* numerically stable softmax, LayerNorm (warp-shuffle reductions) |
| `layers/` | *planned:* linear (forward/backward), multi-head attention, the full block |
| `train/` | *planned:* cross-entropy loss, SGD, AdamW |
| `serve/` | *planned:* greedy / temperature / top-k / top-p sampling, KV cache |
| `rl/` | *planned:* rollouts with per-token log-probs, rewards, GRPO/PPO advantages, clipped policy loss + KL (CPU references exist in `refs/rl.h`) |

```
liteinfer/
├── src/
│   ├── cuda_utils.cuh     # CUDA_CHECK, launch helpers
│   ├── tensor.h           # minimal device tensor
│   ├── main.cu            # CLI entry point (a smoke test for now)
│   └── ops/               # kernels: elementwise today
├── refs/                  # plain C references: the correctness oracle
├── tests/                 # googletest: references + CUDA kernels against them
├── scripts/               # GPU setup, Modal runner, Colab sync
├── notebooks/             # Colab notebook
└── Implementation.md      # design notes and what each step taught
```

**How correctness is checked.** Each CUDA kernel is compared against its C reference on small, seeded inputs (tolerance around 1e-4 for FP32), and every backward pass is checked against finite differences. A later milestone is loading real GPT-2 weights and matching the reference logits; once that passes, every op it uses has been checked.

---

## Roadmap

Each step lands as a working, tested piece, and each one is there for what it teaches.

**Core engine**
- [ ] CUDA foundation: error-checked launches, tensor type (scaffolded, not yet built on a GPU)
- [ ] Op library: matmul (naive + tiled), elementwise, softmax, LayerNorm (CPU matmul reference done)
- [ ] Forward transformer block, verified against a reference
- [ ] Training: cross-entropy, backward pass, AdamW; overfit a single batch
- [ ] Inference: autoregressive generation with sampling + KV cache

**Going deeper**
- [ ] Multi-block GPT-2; load pretrained weights and match logits
- [ ] Mixed precision (FP16)
- [ ] Fused kernels (bias+GELU, flash-attention-style fused attention)
- [ ] Tensor Core (WMMA) matmul
- [ ] Learning-rate schedules, gradient clipping, checkpointing
- [ ] Batched inference, INT8 quantization
- [ ] From-scratch byte-level BPE tokenizer

**RL post-training** *(where training and generation meet: the same model generates, is scored, and is updated)*
- [x] CPU references: log-probs + backward, REINFORCE / GRPO advantages, PPO-clip loss, k3 KL penalty, GRPO on a toy bandit (`refs/rl.h`)
- [ ] Rollout path: batched sampling that returns per-token log-probs and a response mask
- [ ] CUDA kernels: log-softmax + gather (forward/backward), masked PPO-clip + KL loss
- [ ] Checkable rewards on synthetic tasks (addition, reversal, sorting); briefly pretrain, then RL
- [ ] GRPO end-to-end on the GPU with a frozen reference model
- [ ] PPO with a value head + GAE
- [ ] Reward model (GPT-2 with a scalar head) and DPO from preference pairs

**Later topics to explore**
- [ ] Attention variants: grouped-query attention, rotary embeddings (RoPE), ALiBi
- [ ] Mixture-of-Experts (MoE) blocks with token routing
- [ ] Parameter-efficient fine-tuning (LoRA)
- [ ] Speculative decoding, paged attention, continuous batching
- [ ] Multi-GPU: tensor and pipeline parallelism
- [ ] Llama-style blocks (RMSNorm + SwiGLU) on the same kernels

---

## Learning from

LiteInfer leans heavily on these. They're the places to look when something here is unclear:

- **[llm.c](https://github.com/karpathy/llm.c)**: GPT-2 training from scratch in C/CUDA. The closest reference for the kernels and training loop.
- **[nanoGPT](https://github.com/karpathy/nanoGPT)**: the clearest PyTorch picture of GPT-2. Useful as the mental model and for producing reference outputs.
- **[llama.cpp](https://github.com/ggerganov/llama.cpp)**: how a real inference runtime handles sampling, caching, and quantization.

---

## Reading list

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/): read by section as needed.
- [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): compute-bound vs. memory-bound, the lens for every "why is this faster" note.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) and the GPT-2 paper (*Language Models are Unsupervised Multitask Learners*): the architecture.
- [Proximal Policy Optimization](https://arxiv.org/abs/1707.06347) and [DeepSeekMath](https://arxiv.org/abs/2402.03300) (which introduced GRPO): the RL objectives in `refs/rl.h`.
- [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html): where the k3 KL estimator comes from.
- [LoRA](https://arxiv.org/abs/2106.09685), [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/), and [The dynamics of Multi-LoRA RL Inference at Scale](https://labs.baseten.co/081): LoRA, and how it's served for many RL runs at once.

---

## Contributing

This is a personal learning project, but suggestions, corrections, and questions are welcome. The one rule for code is the same as above: anything added comes with a reference implementation and a test.

## License

MIT (or your choice).
