#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace gemm_lab {

inline constexpr std::size_t kQuantBlockSize = 32;

// Q8_0 32要素ごとに float scale (4B) + int8_t[32] (32B) = 36B
struct BlockQ8_0 {
    float scale = 0.0f;
    std::array<std::int8_t, kQuantBlockSize> qs{};
};
static_assert(sizeof(BlockQ8_0) == 36, "BlockQ8_0 must be tightly packed (36 bytes)");

// Q4_0: 32要素ごとにfloat scale (4B) + uint8_t[16] (16B) = 20B
// qs[t] の下位4bit = 要素 t (0..15), 上位4bit = 要素 t+16 (16..31) (値域 0..15, offset +8)
struct BlockQ4_0 {
    float scale = 0.0f;
    std::array<std::uint8_t, kQuantBlockSize / 2> qs{};
};
static_assert(sizeof(BlockQ4_0) == 20, "BlockQ4_0 must be tightly packed (20 bytes)");

struct QuantizedMatrixQ8 {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t blocks_per_row = 0;
    std::vector<BlockQ8_0> blocks;
};

struct QuantizedMatrixQ4 {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t blocks_per_row = 0;
    std::vector<BlockQ4_0> blocks;
};

// FP32 重み行列 W (M x K) をブロック量子化
QuantizedMatrixQ8 quantize_q8_0(std::size_t m, std::size_t k, std::span<const float> w);
QuantizedMatrixQ4 quantize_q4_0(std::size_t m, std::size_t k, std::span<const float> w);

// Q8_0 GEMV: y = dequant(W) * x
void gemv_q8_scalar(const QuantizedMatrixQ8& w,
                    std::span<const float> x,
                    std::span<float> y);
void gemv_q8_avx2(const QuantizedMatrixQ8& w,
                   std::span<const float> x,
                   std::span<float> y);
void gemv_q8_avx2_omp(const QuantizedMatrixQ8& w,
                      std::span<const float> x,
                      std::span<float> y);

// Q4_0 GEMV: y = dequant(W) * x
void gemv_q4_scalar(const QuantizedMatrixQ4& w,
                    std::span<const float> x,
                    std::span<float> y);
void gemv_q4_avx2(const QuantizedMatrixQ4& w,
                   std::span<const float> x,
                   std::span<float> y);
void gemv_q4_avx2_omp(const QuantizedMatrixQ4& w,
                      std::span<const float> x,
                      std::span<float> y);

} // namespace gemm_lab