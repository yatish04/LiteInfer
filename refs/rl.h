#ifndef LITEINFER_REFS_RL_H_
#define LITEINFER_REFS_RL_H_

// CPU reference implementations for LLM RL post-training (REINFORCE / GRPO /
// PPO-clip). These are the correctness oracle for the future CUDA kernels in
// src/rl, and they are written to be read: one concept per function, no
// hidden state, float math in the obvious order.
//
// Shape conventions (row-major, same as the rest of refs/):
//   T  number of token positions in a batch (all sequences flattened)
//   V  vocabulary size
//   logits  [T x V]   tokens / logp / adv / mask  [T]
//
// A sequence-level advantage (one number per sampled response) is broadcast to
// every token of that response; prompt and padding tokens get mask = 0 so they
// contribute nothing to any loss or gradient.

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// Log-probabilities
// ---------------------------------------------------------------------------

// out[i] = log(softmax(x)[i]) for i in [0, n). Subtracts max(x) first so large
// logits do not overflow. `out` may alias `x`.
void log_softmax(const float* x, float* out, int n);

// out[t] = log_softmax(logits[t, :])[tokens[t]] for t in [0, T): the
// log-probability the model assigned to the token that was actually sampled.
void token_logprobs(const float* logits, const int* tokens, float* out, int T,
                    int V);

// Backward of token_logprobs. Given dL/dlogp[t], writes (overwrites)
//   grad_logits[t, j] = grad_logp[t] * (1[j == tokens[t]] - softmax(logits[t])[j]).
void token_logprobs_backward(const float* logits, const int* tokens,
                             const float* grad_logp, float* grad_logits, int T,
                             int V);

// ---------------------------------------------------------------------------
// Advantages (one value per sampled response)
// ---------------------------------------------------------------------------

// REINFORCE with a mean baseline: adv[i] = rewards[i] - mean(rewards).
// Subtracting the baseline leaves the gradient unbiased but cuts its variance.
void reinforce_advantages(const float* rewards, float* adv, int n);

// GRPO group-relative advantages. `rewards` holds num_groups groups of
// group_size samples drawn for the same prompt, stored contiguously. Within
// each group: adv = (r - mean) / (std + eps), with std the population standard
// deviation (divide by group_size). A group where every sample got the same
// reward carries no signal and gets adv = 0.
void grpo_advantages(const float* rewards, float* adv, int num_groups,
                     int group_size, float eps);

// ---------------------------------------------------------------------------
// Losses. Each returns the scalar loss and, if grad_logp is non-NULL, writes
// (overwrites) dLoss/dlogp[t]. Losses are a masked mean over all n tokens
// ("token-level" aggregation). If the mask sums to zero, the loss and all
// gradients are 0.
// ---------------------------------------------------------------------------

// PPO clipped surrogate, as used by PPO and GRPO:
//   ratio_t = exp(logp_t - logp_old_t)
//   obj_t   = min(ratio_t * adv_t, clip(ratio_t, 1 - eps, 1 + eps) * adv_t)
//   loss    = -sum_t(mask_t * obj_t) / sum_t(mask_t)
// The gradient is zero for tokens where the clipped term is the smaller one:
// that is what stops a single update from moving the policy too far.
float ppo_clip_loss(const float* logp, const float* logp_old, const float* adv,
                    const float* mask, float* grad_logp, int n,
                    float clip_eps);

// KL(policy || reference) penalty using the "k3" estimator (Schulman), which
// is always >= 0 and is unbiased when tokens are sampled from the policy:
//   d_t  = logp_ref_t - logp_t
//   kl_t = exp(d_t) - d_t - 1
//   loss = sum_t(mask_t * kl_t) / sum_t(mask_t)
float kl_k3_penalty(const float* logp, const float* logp_ref,
                    const float* mask, float* grad_logp, int n);

// ---------------------------------------------------------------------------
// Sampling utilities (deterministic given a seed, so tests are reproducible)
// ---------------------------------------------------------------------------

// splitmix64 step: advances *state and returns a uniform float in [0, 1).
float rl_uniform(uint64_t* state);

// Inverse-CDF sample from probs[0..n) (assumed to sum to ~1) with uniform u.
int sample_categorical(const float* probs, int n, float u);

// ---------------------------------------------------------------------------
// Toy problem: GRPO on a multi-armed bandit
//
// The smallest possible "LLM" RL problem: no prompt, a one-token response, and
// a vocabulary of num_arms tokens. The policy's parameters are the logits
// themselves. Arm a pays reward 1 with probability arm_reward_prob[a], else 0
// -- a stand-in for a checkable reward such as "the answer is correct".
// It uses exactly the functions above, in the same order a real GRPO step does.
// ---------------------------------------------------------------------------

typedef struct {
  int group_size;    // G: responses sampled per step
  int ppo_epochs;    // gradient steps taken on each batch of rollouts
  float lr;          // SGD learning rate on the logits
  float clip_eps;    // PPO clip range
  float kl_beta;     // weight of the KL penalty to the reference policy
  float adv_eps;     // eps in the GRPO std normalization
} BanditGrpoConfig;

// One GRPO iteration: sample G arms, score them, compute group advantages,
// then run cfg->ppo_epochs updates of (ppo_clip_loss + kl_beta * kl_k3_penalty)
// on `logits` in place. `logits_ref` is the frozen reference policy.
// Returns the mean reward of the sampled group.
float bandit_grpo_step(float* logits, const float* logits_ref,
                       const float* arm_reward_prob, int num_arms,
                       const BanditGrpoConfig* cfg, uint64_t* rng);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LITEINFER_REFS_RL_H_
