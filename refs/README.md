# refs/

Plain-CPU reference implementations — the correctness oracle for every CUDA
kernel in `src/`. Each op here mirrors a kernel and produces the expected output
for small, seeded inputs that the tests in `tests/` check against.

References are written as pure functions (no `main`) declared in a header so a
test can link and call them directly, e.g. `matrix_multiply` in `utils.h`.
`utils_demo.c` is an optional standalone driver: `bazel run //refs:utils_demo`.

`rl.h` holds the RL post-training references (log-probs, GRPO/REINFORCE
advantages, PPO-clip and KL losses with analytic gradients) plus a toy GRPO
bandit: `bazel run //refs:rl_demo` prints the policy converging to the best arm.
