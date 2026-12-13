#pragma once

#include <cstddef>
#include <span>

// c = a * b (A: m x k, B: k x n, C: m x n)
namespace gemm_lab {
void sgemm_naive(
    std::size_t m, std::size_t n, std::size_t k,
    std::span<const float> a, std::span<const float> b,
    std::span<float> c
);

// ループ順序変更
void sgemm_ikj(
    std::size_t m, std::size_t n, std::size_t k,
    std::span<const float> a, std::span<const float> b,
    std::span<float> c
);

// LLM Decode y = w * x
void gemv_fp32(
    std::size_t m, std::size_t k,
    std::span<const float> w, std::span<const float> x,
    std::span<float> y
);

// 実効メモリ帯域幅計測用
void stream_triad(
    std::span<const float> x,
    std::span<const float> y,
    std::span<float> z,
    float alpha
);

} // namespace gemm_lab