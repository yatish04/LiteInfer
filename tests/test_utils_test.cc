// Tests for the comparison helper itself: every kernel test trusts it, so it
// has to fail when it should and say where.

#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "tests/test_utils.h"

namespace {

using liteinfer::test::AllClose;
using liteinfer::test::RandomVector;

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

TEST(AllClose, EqualVectorsPass) {
  EXPECT_TRUE(AllClose({1.0f, -2.0f, 3.5f}, {1.0f, -2.0f, 3.5f}, 0.0f, 0.0f));
  EXPECT_TRUE(AllClose({}, {}, 0.0f, 0.0f));
}

TEST(AllClose, SizeMismatchFails) {
  const auto r = AllClose({1.0f, 2.0f}, {1.0f}, 1.0f, 1.0f);
  EXPECT_FALSE(r);
  EXPECT_NE(std::string(r.message()).find("size mismatch"), std::string::npos);
}

TEST(AllClose, AbsoluteTolerance) {
  EXPECT_TRUE(AllClose({1.0f + 1e-6f}, {1.0f}, 1e-5f, 0.0f));
  EXPECT_FALSE(AllClose({1.001f}, {1.0f}, 1e-5f, 0.0f));
}

TEST(AllClose, RelativeToleranceScalesWithExpected) {
  // A difference of 1 is within 1e-3 relative tolerance of 10000, not of 10.
  EXPECT_TRUE(AllClose({10001.0f}, {10000.0f}, 0.0f, 1e-3f));
  EXPECT_FALSE(AllClose({11.0f}, {10.0f}, 0.0f, 1e-3f));
}

TEST(AllClose, NaNMatchesOnlyNaN) {
  EXPECT_TRUE(AllClose({kNaN}, {kNaN}, 0.0f, 0.0f));
  EXPECT_FALSE(AllClose({kNaN}, {1.0f}, 1e9f, 1e9f));
  EXPECT_FALSE(AllClose({1.0f}, {kNaN}, 1e9f, 1e9f));
}

TEST(AllClose, InfinityMatchesOnlyTheSameInfinity) {
  EXPECT_TRUE(AllClose({kInf, -kInf}, {kInf, -kInf}, 0.0f, 0.0f));
  EXPECT_FALSE(AllClose({kInf}, {-kInf}, 1e9f, 1e9f));
  EXPECT_FALSE(AllClose({kInf}, {3e38f}, 1e9f, 1e9f));
}

TEST(AllClose, ReportsCountAndWorstIndex) {
  const auto r = AllClose({1.0f, 2.5f, 3.0f, 9.0f}, {1.0f, 2.0f, 3.0f, 4.0f},
                          1e-3f, 0.0f);
  ASSERT_FALSE(r);
  const std::string msg = r.message();
  EXPECT_NE(msg.find("2 of 4 elements differ"), std::string::npos) << msg;
  EXPECT_NE(msg.find("worst at index 3"), std::string::npos) << msg;
}

TEST(AllClose, NonFiniteIsReportedAsWorst) {
  const auto r = AllClose({100.0f, kNaN}, {0.0f, 0.0f}, 0.0f, 0.0f);
  ASSERT_FALSE(r);
  EXPECT_NE(std::string(r.message()).find("worst at index 1"), std::string::npos)
      << r.message();
}

TEST(RandomVector, ReproducibleAndInRange) {
  const auto a = RandomVector(1000, 7, -2.0f, 3.0f);
  EXPECT_EQ(a, RandomVector(1000, 7, -2.0f, 3.0f));
  EXPECT_NE(a, RandomVector(1000, 8, -2.0f, 3.0f));
  for (float x : a) {
    EXPECT_GE(x, -2.0f);
    EXPECT_LT(x, 3.0f);
  }
}

}  // namespace
