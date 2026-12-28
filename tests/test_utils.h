#ifndef LITEINFER_TESTS_TEST_UTILS_H_
#define LITEINFER_TESTS_TEST_UTILS_H_

// Shared helpers for comparing kernel output against a reference. CPU-only, so
// they can also be tested (and used) on machines without a GPU.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <sstream>
#include <vector>

#include <gtest/gtest.h>

namespace liteinfer::test {

// n values drawn uniformly from [lo, hi), the same sequence for the same seed.
// (Exact values can differ between standard libraries; tests should only rely
// on them being reproducible on one machine.)
inline std::vector<float> RandomVector(std::size_t n, std::uint32_t seed,
                                       float lo = -1.0f, float hi = 1.0f) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(n);
  for (float& x : v) x = dist(gen);
  return v;
}

// Passes when every element satisfies
//   |actual - expected| <= atol + rtol * |expected|
// (the same rule as numpy.allclose). NaN matches only NaN, and an infinity
// matches only the same infinity. On failure it reports how many elements
// differ and the worst one, so a broken kernel points at an index, not just
// "vectors differ".
//
//   EXPECT_TRUE(AllClose(gpu_out, reference, /*atol=*/1e-6f, /*rtol=*/1e-5f));
inline ::testing::AssertionResult AllClose(const std::vector<float>& actual,
                                           const std::vector<float>& expected,
                                           float atol, float rtol) {
  if (actual.size() != expected.size()) {
    return ::testing::AssertionFailure()
           << "size mismatch: actual has " << actual.size()
           << " elements, expected has " << expected.size();
  }

  std::size_t mismatches = 0;
  std::size_t worst = 0;
  double worst_excess = -1.0;  // how far past the tolerance the worst one is

  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double a = actual[i];
    const double e = expected[i];
    if (a == e) continue;                            // also equal infinities
    if (std::isnan(a) && std::isnan(e)) continue;

    double excess;
    if (!std::isfinite(a) || !std::isfinite(e)) {
      excess = std::numeric_limits<double>::infinity();
    } else {
      const double err = std::fabs(a - e);
      const double tol = atol + rtol * std::fabs(e);
      if (err <= tol) continue;
      excess = err - tol;
    }
    ++mismatches;
    if (excess > worst_excess) {
      worst_excess = excess;
      worst = i;
    }
  }

  if (mismatches == 0) return ::testing::AssertionSuccess();

  std::ostringstream msg;
  msg.precision(9);
  msg << mismatches << " of " << actual.size()
      << " elements differ (atol=" << atol << ", rtol=" << rtol
      << "); worst at index " << worst << ": actual " << actual[worst]
      << ", expected " << expected[worst] << ", |diff| "
      << std::fabs(static_cast<double>(actual[worst]) - expected[worst]);
  return ::testing::AssertionFailure() << msg.str();
}

}  // namespace liteinfer::test

#endif  // LITEINFER_TESTS_TEST_UTILS_H_
