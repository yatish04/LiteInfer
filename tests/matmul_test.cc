#include <vector>

#include <gtest/gtest.h>

#include "refs/utils.h"

namespace {

// C = A(m x k) * B(k x n), with C zero-initialized as the reference expects.
std::vector<float> MatMul(const std::vector<float>& a,
                          const std::vector<float>& b, int m, int n, int k) {
  std::vector<float> c(static_cast<std::size_t>(m) * n, 0.0f);
  matrix_multiply(a.data(), b.data(), c.data(), m, n, k);
  return c;
}

TEST(MatrixMultiply, KnownRectangularResult) {
  // A: 2x4 = 1..8, B: 4x3 = 1..12.
  const std::vector<float> a = {1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<float> b = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  const std::vector<float> expected = {70, 80, 90, 158, 184, 210};
  EXPECT_EQ(MatMul(a, b, /*m=*/2, /*n=*/3, /*k=*/4), expected);
}

TEST(MatrixMultiply, IdentityLeavesMatrixUnchanged) {
  const std::vector<float> id = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  const std::vector<float> x = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  EXPECT_EQ(MatMul(id, x, /*m=*/3, /*n=*/3, /*k=*/3), x);
}

TEST(MatrixMultiply, OneByOne) {
  const std::vector<float> a = {3};
  const std::vector<float> b = {4};
  EXPECT_EQ(MatMul(a, b, /*m=*/1, /*n=*/1, /*k=*/1), std::vector<float>{12});
}

TEST(MatrixMultiply, RowByColumnOuterProduct) {
  // (3x1) * (1x2) -> 3x2 outer product.
  const std::vector<float> a = {1, 2, 3};
  const std::vector<float> b = {10, 20};
  const std::vector<float> expected = {10, 20, 20, 40, 30, 60};
  EXPECT_EQ(MatMul(a, b, /*m=*/3, /*n=*/2, /*k=*/1), expected);
}

}  // namespace
