#include <cmath>
#include <cstdint>
#include <functional>
#include <vector>

#include <gtest/gtest.h>

#include "refs/rl.h"

namespace {

// Central finite difference of f with respect to x[i]. Inputs are float, so
// a relatively large step keeps the round-off error small.
float NumericalGrad(const std::function<float()>& f, std::vector<float>& x,
                    int i, float h = 1e-2f) {
  const float saved = x[i];
  x[i] = saved + h;
  const float up = f();
  x[i] = saved - h;
  const float down = f();
  x[i] = saved;
  return (up - down) / (2.0f * h);
}

// ---------------------------------------------------------------------------
// log_softmax / token_logprobs
// ---------------------------------------------------------------------------

TEST(LogSoftmax, ProbabilitiesSumToOne) {
  const std::vector<float> x = {0.5f, -1.0f, 2.0f, 0.0f};
  std::vector<float> out(x.size());
  log_softmax(x.data(), out.data(), static_cast<int>(x.size()));
  float sum = 0.0f;
  for (float v : out) sum += std::exp(v);
  EXPECT_NEAR(sum, 1.0f, 1e-6f);
}

TEST(LogSoftmax, KnownValueForUniformLogits) {
  const std::vector<float> x = {3.0f, 3.0f, 3.0f, 3.0f};
  std::vector<float> out(x.size());
  log_softmax(x.data(), out.data(), 4);
  for (float v : out) EXPECT_NEAR(v, -std::log(4.0f), 1e-6f);
}

TEST(LogSoftmax, StableForLargeLogits) {
  // Naive exp(1000) overflows; shifting by the max must make these identical.
  const std::vector<float> big = {1000.0f, 1001.0f, 1002.0f};
  const std::vector<float> small = {0.0f, 1.0f, 2.0f};
  std::vector<float> out_big(3), out_small(3);
  log_softmax(big.data(), out_big.data(), 3);
  log_softmax(small.data(), out_small.data(), 3);
  for (int i = 0; i < 3; ++i) {
    ASSERT_TRUE(std::isfinite(out_big[i]));
    EXPECT_NEAR(out_big[i], out_small[i], 1e-5f);
  }
}

TEST(TokenLogprobs, PicksSampledTokenPerRow) {
  // Row 0 uniform over 2 tokens; row 1 strongly prefers token 1.
  const std::vector<float> logits = {0.0f, 0.0f, 0.0f, 10.0f};
  const std::vector<int> tokens = {0, 1};
  std::vector<float> out(2);
  token_logprobs(logits.data(), tokens.data(), out.data(), /*T=*/2, /*V=*/2);
  EXPECT_NEAR(out[0], -std::log(2.0f), 1e-6f);
  EXPECT_NEAR(out[1], -std::log1p(std::exp(-10.0f)), 1e-6f);
}

TEST(TokenLogprobs, BackwardMatchesFiniteDifferences) {
  const int T = 3, V = 4;
  std::vector<float> logits = {0.1f, -0.3f, 0.7f, 0.2f,  //
                               1.0f, 0.0f,  -1.0f, 0.5f,  //
                               -0.2f, 0.4f, 0.3f, -0.6f};
  const std::vector<int> tokens = {2, 0, 3};
  const std::vector<float> weights = {0.5f, -1.5f, 2.0f};  // dL/dlogp

  // L = sum_t weights[t] * logp[t], so dL/dlogp = weights.
  auto loss = [&]() {
    std::vector<float> lp(T);
    token_logprobs(logits.data(), tokens.data(), lp.data(), T, V);
    float l = 0.0f;
    for (int t = 0; t < T; ++t) l += weights[t] * lp[t];
    return l;
  };

  std::vector<float> grad(T * V);
  token_logprobs_backward(logits.data(), tokens.data(), weights.data(),
                          grad.data(), T, V);
  for (int i = 0; i < T * V; ++i) {
    EXPECT_NEAR(grad[i], NumericalGrad(loss, logits, i), 2e-3f) << "i=" << i;
  }
}

// ---------------------------------------------------------------------------
// Advantages
// ---------------------------------------------------------------------------

TEST(ReinforceAdvantages, SubtractsMeanBaseline) {
  const std::vector<float> r = {1.0f, 0.0f, 0.0f, 3.0f};  // mean 1
  std::vector<float> adv(4);
  reinforce_advantages(r.data(), adv.data(), 4);
  const std::vector<float> expected = {0.0f, -1.0f, -1.0f, 2.0f};
  for (int i = 0; i < 4; ++i) EXPECT_NEAR(adv[i], expected[i], 1e-6f);
}

TEST(GrpoAdvantages, NormalizesWithinEachGroup) {
  // Group 0: {1, 0, 1, 0} -> mean 0.5, std 0.5 -> {+1, -1, +1, -1}.
  // Group 1: {2, 4, 6, 8} -> mean 5, std sqrt(5).
  const std::vector<float> r = {1, 0, 1, 0, 2, 4, 6, 8};
  std::vector<float> adv(8);
  grpo_advantages(r.data(), adv.data(), /*num_groups=*/2, /*group_size=*/4,
                  /*eps=*/0.0f);
  const float s5 = std::sqrt(5.0f);
  const std::vector<float> expected = {1, -1, 1, -1,  //
                                       -3 / s5, -1 / s5, 1 / s5, 3 / s5};
  for (int i = 0; i < 8; ++i) EXPECT_NEAR(adv[i], expected[i], 1e-5f);
}

TEST(GrpoAdvantages, ConstantGroupGivesZeroAdvantage) {
  // All samples equally good: nothing to learn from this prompt.
  const std::vector<float> r = {1, 1, 1, 1};
  std::vector<float> adv(4, 123.0f);
  grpo_advantages(r.data(), adv.data(), 1, 4, /*eps=*/1e-6f);
  for (float a : adv) EXPECT_EQ(a, 0.0f);
}

// ---------------------------------------------------------------------------
// PPO clipped surrogate
// ---------------------------------------------------------------------------

TEST(PpoClipLoss, OnPolicyEqualsNegativeMeanAdvantage) {
  // ratio == 1 everywhere, so clipping is inactive: loss = -mean(adv).
  const std::vector<float> logp = {-1.0f, -2.0f, -0.5f};
  const std::vector<float> adv = {1.0f, -2.0f, 4.0f};
  const std::vector<float> mask = {1, 1, 1};
  std::vector<float> grad(3);
  const float loss = ppo_clip_loss(logp.data(), logp.data(), adv.data(),
                                   mask.data(), grad.data(), 3, 0.2f);
  EXPECT_NEAR(loss, -1.0f, 1e-6f);
  for (int t = 0; t < 3; ++t) EXPECT_NEAR(grad[t], -adv[t] / 3.0f, 1e-6f);
}

TEST(PpoClipLoss, ClippedTokensGetZeroGradient) {
  // Ratios 0.5 and 1.5 with eps = 0.2. Which term min() picks depends on the
  // sign of the advantage:
  //   ratio 0.5, adv > 0 -> unclipped (0.5A < 0.8A)  -> gradient flows
  //   ratio 1.5, adv > 0 -> clipped   (1.2A < 1.5A)  -> no gradient
  //   ratio 0.5, adv < 0 -> clipped   (0.8A < 0.5A)  -> no gradient
  //   ratio 1.5, adv < 0 -> unclipped (1.5A < 1.2A)  -> gradient flows
  const std::vector<float> logp_old = {0.0f, 0.0f, 0.0f, 0.0f};
  const std::vector<float> logp = {std::log(0.5f), std::log(1.5f),
                                   std::log(0.5f), std::log(1.5f)};
  const std::vector<float> adv = {1.0f, 1.0f, -1.0f, -1.0f};
  const std::vector<float> mask = {1, 1, 1, 1};
  std::vector<float> grad(4);
  const float loss = ppo_clip_loss(logp.data(), logp_old.data(), adv.data(),
                                   mask.data(), grad.data(), 4, 0.2f);
  // objs = {0.5, 1.2, -0.8, -1.5} -> loss = -(-0.6) / 4.
  EXPECT_NEAR(loss, 0.15f, 1e-5f);
  EXPECT_NEAR(grad[0], -0.5f / 4.0f, 1e-6f);
  EXPECT_EQ(grad[1], 0.0f);
  EXPECT_EQ(grad[2], 0.0f);
  EXPECT_NEAR(grad[3], 1.5f / 4.0f, 1e-6f);
}

TEST(PpoClipLoss, MaskedTokensAreIgnored) {
  // Token 1 is a prompt token: changing its values must not change anything.
  const std::vector<float> logp_old = {0.0f, 0.0f};
  const std::vector<float> logp = {0.1f, 5.0f};
  const std::vector<float> adv = {2.0f, 100.0f};
  const std::vector<float> mask = {1, 0};
  std::vector<float> grad(2);
  const float loss = ppo_clip_loss(logp.data(), logp_old.data(), adv.data(),
                                   mask.data(), grad.data(), 2, 0.2f);
  EXPECT_NEAR(loss, -std::exp(0.1f) * 2.0f, 1e-5f);
  EXPECT_EQ(grad[1], 0.0f);
}

TEST(PpoClipLoss, EmptyMaskGivesZero) {
  const std::vector<float> v = {1.0f, 2.0f};
  const std::vector<float> mask = {0, 0};
  std::vector<float> grad(2, 7.0f);
  EXPECT_EQ(ppo_clip_loss(v.data(), v.data(), v.data(), mask.data(),
                          grad.data(), 2, 0.2f),
            0.0f);
  EXPECT_EQ(grad[0], 0.0f);
  EXPECT_EQ(grad[1], 0.0f);
}

TEST(PpoClipLoss, GradientMatchesFiniteDifferences) {
  // Ratios chosen well away from 1 +/- eps so the finite-difference step never
  // crosses a clip boundary.
  std::vector<float> logp = {std::log(0.5f), std::log(0.95f), std::log(1.05f),
                             std::log(1.5f), std::log(0.7f), std::log(1.4f)};
  const std::vector<float> logp_old(6, 0.0f);
  const std::vector<float> adv = {1.0f, -0.5f, 2.0f, -1.0f, -3.0f, 0.5f};
  const std::vector<float> mask = {1, 1, 1, 1, 1, 0.5f};
  auto loss = [&]() {
    return ppo_clip_loss(logp.data(), logp_old.data(), adv.data(), mask.data(),
                         nullptr, 6, 0.2f);
  };
  std::vector<float> grad(6);
  ppo_clip_loss(logp.data(), logp_old.data(), adv.data(), mask.data(),
                grad.data(), 6, 0.2f);
  for (int i = 0; i < 6; ++i) {
    EXPECT_NEAR(grad[i], NumericalGrad(loss, logp, i, 1e-3f), 2e-3f)
        << "i=" << i;
  }
}

// ---------------------------------------------------------------------------
// KL penalty
// ---------------------------------------------------------------------------

TEST(KlK3Penalty, ZeroWhenPolicyMatchesReference) {
  const std::vector<float> logp = {-1.0f, -0.2f, -3.0f};
  const std::vector<float> mask = {1, 1, 1};
  std::vector<float> grad(3, 9.0f);
  EXPECT_NEAR(kl_k3_penalty(logp.data(), logp.data(), mask.data(), grad.data(),
                            3),
              0.0f, 1e-7f);
  for (float g : grad) EXPECT_NEAR(g, 0.0f, 1e-7f);
}

TEST(KlK3Penalty, NonNegativeAndMatchesFiniteDifferences) {
  std::vector<float> logp = {-1.0f, -0.2f, -3.0f, -0.7f};
  const std::vector<float> logp_ref = {-1.5f, -0.1f, -2.0f, -0.7f};
  const std::vector<float> mask = {1, 1, 1, 1};
  auto loss = [&]() {
    return kl_k3_penalty(logp.data(), logp_ref.data(), mask.data(), nullptr, 4);
  };
  EXPECT_GT(loss(), 0.0f);
  std::vector<float> grad(4);
  kl_k3_penalty(logp.data(), logp_ref.data(), mask.data(), grad.data(), 4);
  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(grad[i], NumericalGrad(loss, logp, i, 1e-3f), 2e-3f)
        << "i=" << i;
  }
}

// ---------------------------------------------------------------------------
// End-to-end gradient: logits -> logprobs -> PPO + KL loss
// ---------------------------------------------------------------------------

TEST(GrpoLoss, ChainedGradientMatchesFiniteDifferences) {
  const int T = 3, V = 3;
  std::vector<float> logits = {0.2f, -0.1f, 0.4f,  //
                               0.0f, 0.3f,  -0.5f,  //
                               0.6f, 0.1f,  -0.2f};
  const std::vector<int> tokens = {1, 2, 0};
  const std::vector<float> adv = {1.0f, -1.0f, 0.5f};
  const std::vector<float> mask = {1, 1, 1};
  const float beta = 0.1f;

  // Old and reference log-probs are fixed constants from a nearby policy.
  std::vector<float> logp_old(T), logp_ref(T);
  {
    std::vector<float> shifted = logits;
    for (float& v : shifted) v *= 0.9f;
    token_logprobs(shifted.data(), tokens.data(), logp_old.data(), T, V);
    token_logprobs(shifted.data(), tokens.data(), logp_ref.data(), T, V);
  }

  auto loss = [&]() {
    std::vector<float> lp(T);
    token_logprobs(logits.data(), tokens.data(), lp.data(), T, V);
    return ppo_clip_loss(lp.data(), logp_old.data(), adv.data(), mask.data(),
                         nullptr, T, 0.2f) +
           beta * kl_k3_penalty(lp.data(), logp_ref.data(), mask.data(),
                                nullptr, T);
  };

  std::vector<float> lp(T), g_pg(T), g_kl(T), grad(T * V);
  token_logprobs(logits.data(), tokens.data(), lp.data(), T, V);
  ppo_clip_loss(lp.data(), logp_old.data(), adv.data(), mask.data(),
                g_pg.data(), T, 0.2f);
  kl_k3_penalty(lp.data(), logp_ref.data(), mask.data(), g_kl.data(), T);
  for (int t = 0; t < T; ++t) g_pg[t] += beta * g_kl[t];
  token_logprobs_backward(logits.data(), tokens.data(), g_pg.data(),
                          grad.data(), T, V);

  for (int i = 0; i < T * V; ++i) {
    EXPECT_NEAR(grad[i], NumericalGrad(loss, logits, i, 1e-3f), 2e-3f)
        << "i=" << i;
  }
}

// ---------------------------------------------------------------------------
// Sampling + toy bandit
// ---------------------------------------------------------------------------

TEST(Sampling, UniformIsInRangeAndDeterministic) {
  uint64_t a = 42, b = 42;
  for (int i = 0; i < 1000; ++i) {
    const float u = rl_uniform(&a);
    ASSERT_GE(u, 0.0f);
    ASSERT_LT(u, 1.0f);
    ASSERT_EQ(u, rl_uniform(&b));
  }
}

TEST(Sampling, CategoricalFollowsCdf) {
  const std::vector<float> p = {0.25f, 0.5f, 0.25f};
  EXPECT_EQ(sample_categorical(p.data(), 3, 0.0f), 0);
  EXPECT_EQ(sample_categorical(p.data(), 3, 0.24f), 0);
  EXPECT_EQ(sample_categorical(p.data(), 3, 0.26f), 1);
  EXPECT_EQ(sample_categorical(p.data(), 3, 0.74f), 1);
  EXPECT_EQ(sample_categorical(p.data(), 3, 0.76f), 2);
  EXPECT_EQ(sample_categorical(p.data(), 3, 0.999999f), 2);
}

TEST(BanditGrpo, LearnsToPreferTheBestArm) {
  constexpr int kArms = 4;
  const float arm_reward_prob[kArms] = {0.2f, 0.5f, 0.8f, 0.3f};
  float logits[kArms] = {0, 0, 0, 0};
  const float logits_ref[kArms] = {0, 0, 0, 0};
  BanditGrpoConfig cfg;
  cfg.group_size = 8;
  cfg.ppo_epochs = 2;
  cfg.lr = 0.5f;
  cfg.clip_eps = 0.2f;
  cfg.kl_beta = 0.01f;
  cfg.adv_eps = 1e-6f;
  uint64_t rng = 1234;

  float early = 0.0f, late = 0.0f;
  for (int step = 0; step < 200; ++step) {
    const float r =
        bandit_grpo_step(logits, logits_ref, arm_reward_prob, kArms, &cfg, &rng);
    if (step < 20) early += r / 20.0f;
    if (step >= 180) late += r / 20.0f;
  }

  float logp[kArms];
  log_softmax(logits, logp, kArms);
  EXPECT_GT(std::exp(logp[2]), 0.9f) << "policy should concentrate on arm 2";
  EXPECT_GT(late, early) << "average reward should improve";
}

}  // namespace
