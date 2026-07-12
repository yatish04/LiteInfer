# refs/

NumPy / PyTorch reference implementations — the correctness oracle for every
CUDA kernel in `src/`. Each op here mirrors a kernel and produces the expected
output for small, seeded inputs that the tests in `tests/` check against.
