#include "gemm_lab/quant_gemv.hpp"
#include "gemm_lab/sgemm.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

namespace gemm_lab{
namespace {

double cosine_similarity(std::span<const float> a, std::span<const float> b) {
    double dot = 0.0;
    double norm_a = 0.0;
    double norm_b = 0.0;
    for (std::size_t i = 0; i <a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        norm_a += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        norm_b += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / (std::sqrt(norm_a) * std::sqrt(norm_b));
}

TEST(QuantGemvTest, Q8Avx2AndOmpMatchScalarNonMultipleOf32) {
    const std::size_t m = 73;
    const std::size_t k = 157;

    std::mt19937 rng(101);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> w(m * k);
    std::vector<float> x(k);
    for (float& v : w) v = dist(rng);
    for (float& v : x) v = dist(rng);

    // 0だげの行を混ぜて scale == 0のコーナーケース検証
    for (std::size_t j = 0; j < k; ++j) w[0 * k + j] = 0.0f;

    const auto w_q8 = quantize_q8_0(m, k, w);

    std::vector<float> y_fp32(m, 0.0f);
    std::vector<float> y_scalar(m, 0.0f);
    std::vector<float> y_avx2(m, 0.0f);
    std::vector<float> y_omp(m, 0.0f);

    gemv_fp32(m, k, w, x, y_fp32);
    gemv_q8_scalar(w_q8, x, y_scalar);
    gemv_q8_avx2(w_q8, x, y_avx2);
    gemv_q8_avx2_omp(w_q8, x, y_omp);

    EXPECT_FLOAT_EQ(y_scalar[0], 0.0f);
    EXPECT_FLOAT_EQ(y_avx2[0], 0.0f);
    EXPECT_FLOAT_EQ(y_omp[0], 0.0f);

    for (std::size_t i = 0; i< m; ++i) {
        EXPECT_NEAR(y_avx2[i], y_scalar[i], 1e-3f);
        EXPECT_NEAR(y_omp[i], y_scalar[i], 1e-3f);
    }

    EXPECT_GT(cosine_similarity(y_fp32, y_avx2), 0.9999);
}

TEST(QuantGemvTest, Q4Avx2AndOmpMatchScalarNonMultipleOf32) {
    const std::size_t m = 73;
    const std::size_t k = 157;

    std::mt19937 rng(202);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> w(m * k);
    std::vector<float> x(k);
    for (float& v : w) v = dist(rng);
    for (float& v : x) v = dist(rng);

    // 0だけの行でコーナーケース
    for (std::size_t j = 0; j < k; ++j) w[0 * k + j] = 0.0f;

    const auto w_q4 = quantize_q4_0(m, k, w);

    std::vector<float> y_fp32(m, 0.0f);
    std::vector<float> y_scalar(m, 0.0f);
    std::vector<float> y_avx2(m, 0.0f);
    std::vector<float> y_omp(m, 0.0f);

    gemv_fp32(m, k, w, x, y_fp32);
    gemv_q4_scalar(w_q4, x, y_scalar);
    gemv_q4_avx2(w_q4, x, y_avx2);
    gemv_q4_avx2_omp(w_q4, x, y_omp);

    EXPECT_FLOAT_EQ(y_scalar[0], 0.0f);
    EXPECT_FLOAT_EQ(y_avx2[0], 0.0f);
    EXPECT_FLOAT_EQ(y_omp[0], 0.0f);

    for (std::size_t i = 0; i< m; ++i) {
        EXPECT_NEAR(y_avx2[i], y_scalar[i], 1e-3f);
        EXPECT_NEAR(y_omp[i], y_scalar[i], 1e-3f);
    }

    EXPECT_GT(cosine_similarity(y_fp32, y_avx2), 0.99);
}

} // namespace
} // namespace gemm_lab