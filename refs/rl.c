#include "rl.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------------------
// Log-probabilities
// ---------------------------------------------------------------------------

void log_softmax(const float* x, float* out, int n) {
  float max = x[0];
  for (int i = 1; i < n; i++) {
    if (x[i] > max) max = x[i];
  }
  float sum = 0.0f;
  for (int i = 0; i < n; i++) {
    sum += expf(x[i] - max);
  }
  const float log_sum = logf(sum);
  for (int i = 0; i < n; i++) {
    out[i] = x[i] - max - log_sum;
  }
}

void token_logprobs(const float* logits, const int* tokens, float* out, int T,
                    int V) {
  float* row = (float*)malloc((size_t)V * sizeof(float));
  for (int t = 0; t < T; t++) {
    log_softmax(logits + t * V, row, V);
    out[t] = row[tokens[t]];
  }
  free(row);
}

void token_logprobs_backward(const float* logits, const int* tokens,
                             const float* grad_logp, float* grad_logits, int T,
                             int V) {
  for (int t = 0; t < T; t++) {
    const float* x = logits + t * V;
    float* g = grad_logits + t * V;
    // softmax = exp(log_softmax); reuse g as scratch for log_softmax.
    log_softmax(x, g, V);
    for (int j = 0; j < V; j++) {
      const float p = expf(g[j]);
      const float onehot = (j == tokens[t]) ? 1.0f : 0.0f;
      g[j] = grad_logp[t] * (onehot - p);
    }
  }
}

// ---------------------------------------------------------------------------
// Advantages
// ---------------------------------------------------------------------------

void reinforce_advantages(const float* rewards, float* adv, int n) {
  float mean = 0.0f;
  for (int i = 0; i < n; i++) mean += rewards[i];
  mean /= (float)n;
  for (int i = 0; i < n; i++) adv[i] = rewards[i] - mean;
}

void grpo_advantages(const float* rewards, float* adv, int num_groups,
                     int group_size, float eps) {
  for (int g = 0; g < num_groups; g++) {
    const float* r = rewards + g * group_size;
    float* a = adv + g * group_size;

    float mean = 0.0f;
    for (int i = 0; i < group_size; i++) mean += r[i];
    mean /= (float)group_size;

    float var = 0.0f;
    for (int i = 0; i < group_size; i++) var += (r[i] - mean) * (r[i] - mean);
    var /= (float)group_size;
    const float std = sqrtf(var);

    for (int i = 0; i < group_size; i++) a[i] = (r[i] - mean) / (std + eps);
  }
}

// ---------------------------------------------------------------------------
// Losses
// ---------------------------------------------------------------------------

static float mask_sum(const float* mask, int n) {
  float s = 0.0f;
  for (int t = 0; t < n; t++) s += mask[t];
  return s;
}

float ppo_clip_loss(const float* logp, const float* logp_old, const float* adv,
                    const float* mask, float* grad_logp, int n,
                    float clip_eps) {
  const float denom = mask_sum(mask, n);
  if (grad_logp) memset(grad_logp, 0, (size_t)n * sizeof(float));
  if (denom == 0.0f) return 0.0f;

  float total = 0.0f;
  for (int t = 0; t < n; t++) {
    if (mask[t] == 0.0f) continue;
    const float ratio = expf(logp[t] - logp_old[t]);
    float clipped = ratio;
    if (clipped < 1.0f - clip_eps) clipped = 1.0f - clip_eps;
    if (clipped > 1.0f + clip_eps) clipped = 1.0f + clip_eps;

    const float unclipped_obj = ratio * adv[t];
    const float clipped_obj = clipped * adv[t];
    const int use_unclipped = unclipped_obj <= clipped_obj;
    const float obj = use_unclipped ? unclipped_obj : clipped_obj;
    total += mask[t] * obj;

    if (grad_logp) {
      // d(ratio)/d(logp) = ratio. The clipped branch is constant in logp
      // (clip() is flat outside its range), so it contributes no gradient.
      const float dobj = use_unclipped ? adv[t] * ratio : 0.0f;
      grad_logp[t] = -mask[t] * dobj / denom;
    }
  }
  return -total / denom;
}

float kl_k3_penalty(const float* logp, const float* logp_ref,
                    const float* mask, float* grad_logp, int n) {
  const float denom = mask_sum(mask, n);
  if (grad_logp) memset(grad_logp, 0, (size_t)n * sizeof(float));
  if (denom == 0.0f) return 0.0f;

  float total = 0.0f;
  for (int t = 0; t < n; t++) {
    if (mask[t] == 0.0f) continue;
    const float d = logp_ref[t] - logp[t];
    const float e = expf(d);
    total += mask[t] * (e - d - 1.0f);
    // d/dlogp [exp(d) - d - 1] with dd/dlogp = -1  =>  1 - exp(d).
    if (grad_logp) grad_logp[t] = mask[t] * (1.0f - e) / denom;
  }
  return total / denom;
}

// ---------------------------------------------------------------------------
// Sampling utilities
// ---------------------------------------------------------------------------

float rl_uniform(uint64_t* state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  // Top 24 bits -> exactly representable float in [0, 1).
  return (float)(z >> 40) / 16777216.0f;
}

int sample_categorical(const float* probs, int n, float u) {
  float cdf = 0.0f;
  for (int i = 0; i < n; i++) {
    cdf += probs[i];
    if (u < cdf) return i;
  }
  return n - 1;  // guards against probs summing to slightly under 1
}

// ---------------------------------------------------------------------------
// Toy problem: GRPO on a multi-armed bandit
// ---------------------------------------------------------------------------

// Fills each of the G rows of `rows` [G x V] with the same logits: with no
// prompt, every sample in the group sees the same distribution.
static void broadcast_rows(const float* logits, float* rows, int G, int V) {
  for (int g = 0; g < G; g++) {
    memcpy(rows + g * V, logits, (size_t)V * sizeof(float));
  }
}

float bandit_grpo_step(float* logits, const float* logits_ref,
                       const float* arm_reward_prob, int num_arms,
                       const BanditGrpoConfig* cfg, uint64_t* rng) {
  const int G = cfg->group_size;
  const int V = num_arms;

  float* probs = (float*)malloc((size_t)V * sizeof(float));
  float* rows = (float*)malloc((size_t)G * (size_t)V * sizeof(float));
  float* grad_rows = (float*)malloc((size_t)G * (size_t)V * sizeof(float));
  int* arms = (int*)malloc((size_t)G * sizeof(int));
  float* rewards = (float*)malloc((size_t)G * sizeof(float));
  float* adv = (float*)malloc((size_t)G * sizeof(float));
  float* mask = (float*)malloc((size_t)G * sizeof(float));
  float* logp = (float*)malloc((size_t)G * sizeof(float));
  float* logp_old = (float*)malloc((size_t)G * sizeof(float));
  float* logp_ref = (float*)malloc((size_t)G * sizeof(float));
  float* grad_pg = (float*)malloc((size_t)G * sizeof(float));
  float* grad_kl = (float*)malloc((size_t)G * sizeof(float));

  // 1. Rollout: sample G responses from the current policy and keep their
  //    log-probs. These are "old" log-probs for the PPO ratio.
  log_softmax(logits, probs, V);
  for (int j = 0; j < V; j++) probs[j] = expf(probs[j]);
  for (int g = 0; g < G; g++) {
    arms[g] = sample_categorical(probs, V, rl_uniform(rng));
    mask[g] = 1.0f;  // every token here is a response token
  }
  broadcast_rows(logits, rows, G, V);
  token_logprobs(rows, arms, logp_old, G, V);

  // 2. Reward: a checkable, binary reward.
  float mean_reward = 0.0f;
  for (int g = 0; g < G; g++) {
    rewards[g] = (rl_uniform(rng) < arm_reward_prob[arms[g]]) ? 1.0f : 0.0f;
    mean_reward += rewards[g];
  }
  mean_reward /= (float)G;

  // 3. Advantages relative to the group (one group, one "prompt").
  grpo_advantages(rewards, adv, /*num_groups=*/1, G, cfg->adv_eps);

  // 4. Reference log-probs from the frozen policy.
  broadcast_rows(logits_ref, rows, G, V);
  token_logprobs(rows, arms, logp_ref, G, V);

  // 5. Policy update: a few epochs of SGD on the same rollouts.
  for (int epoch = 0; epoch < cfg->ppo_epochs; epoch++) {
    broadcast_rows(logits, rows, G, V);
    token_logprobs(rows, arms, logp, G, V);

    ppo_clip_loss(logp, logp_old, adv, mask, grad_pg, G, cfg->clip_eps);
    kl_k3_penalty(logp, logp_ref, mask, grad_kl, G);
    for (int g = 0; g < G; g++) grad_pg[g] += cfg->kl_beta * grad_kl[g];

    // Backprop through log-softmax, then sum over rows: every row is a view
    // of the same parameter vector.
    token_logprobs_backward(rows, arms, grad_pg, grad_rows, G, V);
    for (int j = 0; j < V; j++) {
      float grad = 0.0f;
      for (int g = 0; g < G; g++) grad += grad_rows[g * V + j];
      logits[j] -= cfg->lr * grad;
    }
  }

  free(probs);
  free(rows);
  free(grad_rows);
  free(arms);
  free(rewards);
  free(adv);
  free(mask);
  free(logp);
  free(logp_old);
  free(logp_ref);
  free(grad_pg);
  free(grad_kl);
  return mean_reward;
}
