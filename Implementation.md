#### Implementation Scratch Pad

- Lets implement C versions of everything and then slowly adopt into efficient CUDA versions
- For KV cache, during model load time, we get to know the n_layer params from the config. During startup of inference engine, we allocate n_layers (n_layers means the number of transformer blocks)

#### RL post-training

- Same "C first" rule: `refs/rl.{h,c}` holds the RL math as pure functions; CUDA kernels in `src/rl` must match them.
- Data layout: all response tokens flattened to `[T]`, logits `[T x V]`. A sequence-level advantage is broadcast to each of its tokens; prompt/padding tokens get `mask = 0`.
- Loss aggregation is a token-level masked mean over the whole batch (not mean-per-sequence then mean). Changing this changes how long responses are weighted.
- GRPO std is the population std (divide by G). A group with identical rewards gets advantage 0: no signal.
- KL uses the k3 estimator `exp(d) - d - 1`, `d = logp_ref - logp`: always >= 0, unbiased under on-policy samples.
- The PPO ratio uses `logp_old` captured at rollout time. Because rollout and training share kernels here, on the first epoch `logp == logp_old` up to float error; if they drift apart, the sampling and training paths compute log-probs differently (a real bug class in split RL stacks).
- Order of a GRPO step: rollout (sample + logp_old) → reward → group advantages → ref logprobs → K epochs of (recompute logp, PPO-clip + beta*KL, backward, update). `bandit_grpo_step` in `refs/rl.c` is this loop at toy scale.
