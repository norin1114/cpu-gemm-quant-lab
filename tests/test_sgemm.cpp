#include "gemm_lab/sgemm.hpp"

#include <gtest/gtest.h>

#include <random>
#include <vector>

namespace gemm_lab {
namespace {

TEST(SgemmTest, SmallKnownMatrix) {
    // A (2*3) * B (3*2) = C (2*2)
    const std::vector<float> A = {1.0f, 2.0f, 3.0f,
                                  4.0f, 5.0f, 6.0f};
    const std::vector<float> B = {7.0f, 8.0f,
                                  9.0f, 10.0f,
                                  11.0f, 12.0f};
    std::vector<float> C(4, 0.0f);

    sgemm_naive(2, 2, 3, A, B, C);

    EXPECT_NEAR(C[0], 58.0f, 1e-5);
    EXPECT_NEAR(C[1], 64.0f, 1e-5);
    EXPECT_NEAR(C[2], 139.0f, 1e-5);
    EXPECT_NEAR(C[3], 154.0f, 1e-5);
}

TEST(SgemmTest, IdentityMatrixNonPowerOfTwo) {
    const std::size_t n = 13;
    std::vector<float> A(n * n, 0.0f);
    std::vector<float> identity(n * n, 0.0f);
    std::vector<float> C(n * n, 0.0f);

    for (std::size_t i = 0; i < n; ++i) {
        identity[i * n + i] = 1.0f;
        for (std::size_t j = 0; j < n; ++j) {
            A[i * n + j] = static_cast<float>(i * n + j) * 0.5f;
        }
    }

    sgemm_naive(n, n, n, A, identity, C);

    for (std::size_t i = 0; i < n * n; ++i) {
        EXPECT_NEAR(C[i], A[i], 1e-5);
    }
}

TEST(SgemmTest, IkjMatchesNaiveRandomNonSquare) {
  const std::size_t m = 67;
  const std::size_t k = 53;
  const std::size_t n = 71;

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> a(m * k);
  std::vector<float> b(k * n);
  for (float& v : a) v = dist(rng);
  for (float& v : b) v = dist(rng);

  std::vector<float> c_naive(m * n, 0.0f);
  std::vector<float> c_ikj(m * n, 0.0f);

  sgemm_naive(m, n, k, a, b, c_naive);
  sgemm_ikj(m, n, k, a, b, c_ikj);

  for (std::size_t i = 0; i < m * n; ++i) {
    EXPECT_NEAR(c_ikj[i], c_naive[i], 1e-3f);
  }
}

TEST(GemvTest, SmallKnownVector) {
  // W (2x3) * x (3) = y (2)
  const std::vector<float> w = {1.0f, 2.0f, 3.0f,
                                4.0f, 5.0f, 6.0f};
  const std::vector<float> x = {10.0f, 20.0f, 30.0f};
  std::vector<float> y(2, 0.0f);

  gemv_fp32(2, 3, w, x, y);

  EXPECT_NEAR(y[0], 140.0f, 1e-5f);
  EXPECT_NEAR(y[1], 320.0f, 1e-5f);
}

} // namespace
} // namespace gemm_lab