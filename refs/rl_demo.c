#include <math.h>
#include <stdio.h>

#include "rl.h"

// Trains a uniform policy on a 4-armed bandit with GRPO and prints how the
// policy shifts toward the best arm (arm 2, which pays off 80% of the time).
//   bazel run //refs:rl_demo
int main(void) {
  enum { kArms = 4, kSteps = 200 };
  const float arm_reward_prob[kArms] = {0.2f, 0.5f, 0.8f, 0.3f};
  float logits[kArms] = {0};
  const float logits_ref[kArms] = {0};
  const BanditGrpoConfig cfg = {
      .group_size = 8,
      .ppo_epochs = 2,
      .lr = 0.5f,
      .clip_eps = 0.2f,
      .kl_beta = 0.01f,
      .adv_eps = 1e-6f,
  };
  uint64_t rng = 1234;

  printf("step  reward(avg10)  p(arm0..arm3)\n");
  float window = 0.0f;
  for (int step = 1; step <= kSteps; step++) {
    window += bandit_grpo_step(logits, logits_ref, arm_reward_prob, kArms,
                               &cfg, &rng);
    if (step % 10 == 0) {
      float p[kArms];
      log_softmax(logits, p, kArms);
      printf("%4d  %13.3f ", step, window / 10.0f);
      for (int a = 0; a < kArms; a++) printf(" %.3f", expf(p[a]));
      printf("\n");
      window = 0.0f;
    }
  }
  return 0;
}
