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

// タイリング
void sgemm_tiled(
    std::size_t m, std::size_t n, std::size_t k,
    std::span<const float> a, std::span<const float> b,
    std::span<float> c
);

// タイリング + 4x8レジスタブロッキング + AVX2/FMA + OpenMP SGEMM
void sgemm_avx2_omp(
    std::size_t m, std::size_t n, std::size_t k,
    std::span<const float> a, std::span<const float> b,
    std::span<float> c
);

// BLISスタイル パッキング + 6*16 マイクロカーネル
void sgemm_packed_avx2_omp(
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

//AVX2/FMA 並列累積による FP32 GEMV (vaddss 8連ボトルネック改善)
void gemv_fp32_avx2(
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

// マルチスレッド比較用
void gemv_fp32_avx2_omp(std::size_t m, std::size_t k,
                       std::span<const float> w,
                       std::span<const float> x,
                       std::span<float> y);

void stream_triad_omp(std::span<const float> x,
                     std::span<const float> y,
                     std::span<float> z,
                     float alpha);

} // namespace gemm_lab