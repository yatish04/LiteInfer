#include <cstddef>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "refs/elementwise.h"
#include "src/kernels/elementwise.cuh"
#include "tests/cuda_test_utils.cuh"
#include "tests/test_utils.h"

namespace {

using liteinfer::test::AllClose;
using liteinfer::test::DeviceBuffer;
using liteinfer::test::RandomVector;

// Extra elements after the real output, pre-filled with a sentinel. A kernel
// whose bounds check is wrong writes into them. 1024 covers several whole
// blocks, more than any launch can overshoot by.
constexpr std::size_t kGuard = 1024;
constexpr float kSentinel = -12345.0f;

// Sizes chosen to hit every launch shape: empty, one thread, just under, at,
// and just over one block of 256, and many blocks with a ragged last one.
class AddTest : public ::testing::TestWithParam<int> {};

TEST_P(AddTest, MatchesReferenceAndStaysInBounds) {
  const int n = GetParam();
  const std::size_t un = static_cast<std::size_t>(n);
  const std::vector<float> a = RandomVector(un, /*seed=*/1);
  const std::vector<float> b = RandomVector(un, /*seed=*/2);
  std::vector<float> expected(un);
  add_ref(a.data(), b.data(), expected.data(), n);

  DeviceBuffer da(a), db(b);
  DeviceBuffer dout(std::vector<float>(un + kGuard, kSentinel));
  liteinfer::kernels::Add(da.get(), db.get(), dout.get(), n);
  const std::vector<float> out = dout.ToHost();

  const std::vector<float> body(out.begin(), out.begin() + n);
  const std::vector<float> guard(out.begin() + n, out.end());
  // A single float add is correctly rounded on both CPU and GPU, so the
  // results must match exactly. Kernels with reductions will need tolerances.
  EXPECT_TRUE(AllClose(body, expected, /*atol=*/0.0f, /*rtol=*/0.0f));
  EXPECT_TRUE(AllClose(guard, std::vector<float>(kGuard, kSentinel), 0.0f, 0.0f))
      << "the kernel wrote past element n";
}

INSTANTIATE_TEST_SUITE_P(Sizes, AddTest,
                         ::testing::Values(0, 1, 255, 256, 257, (1 << 20) + 3),
                         [](const ::testing::TestParamInfo<int>& info) {
                           return "n" + std::to_string(info.param);
                         });

}  // namespace
