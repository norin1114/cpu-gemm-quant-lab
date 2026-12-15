#include "gemm_lab/quant_gemv.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace gemm_lab {

namespace {

#if defined(__AVX2__) && defined(__FMA__)
inline float hsum256_ps(__m256 v) {
    const __m128 low = _mm256_castps256_ps128(v);
    const __m128 high = _mm256_extractf128_ps(v, 1);
    __m128 sum128 = _mm_add_ps(low, high);
    __m128 shuf = _mm_movehdup_ps(sum128);
    sum128 = _mm_add_ps(sum128, shuf);
    shuf = _mm_movehl_ps(shuf, sum128);
    sum128 = _mm_add_ss(sum128, shuf);
    return _mm_cvtss_f32(sum128);
}

inline float dot_row_q8_avx2(const BlockQ8_0* row_blocks,
                             std::size_t cols,
                             const float* x_ptr) {
    const std::size_t full_blocks = cols / kQuantBlockSize;
    __m256 total_acc = _mm256_setzero_ps();

    for (std::size_t b = 0; b < full_blocks; ++b) {
        const BlockQ8_0& blk = row_blocks[b];
        const std::int8_t* q_ptr = blk.qs.data();
        const float* x_blk = x_ptr + b * kQuantBlockSize;

        // 8個のint8(64bit = epi64)128bitレジスタの下半分に入れ、int32->floatにして積和
        const __m256 qf0 = _mm256_cvtepi32_ps(
            _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q_ptr + 0))));
        const __m256 qf1 = _mm256_cvtepi32_ps(
            _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q_ptr + 8))));
        const __m256 qf2 = _mm256_cvtepi32_ps(
            _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q_ptr + 16))));
        const __m256 qf3 = _mm256_cvtepi32_ps(
            _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q_ptr + 24))));
        
        __m256 acc0 = _mm256_mul_ps(qf0, _mm256_loadu_ps(x_blk + 0));
        __m256 acc1 = _mm256_mul_ps(qf1, _mm256_loadu_ps(x_blk + 8));
        acc0 = _mm256_fmadd_ps(qf2, _mm256_loadu_ps(x_blk + 16), acc0);
        acc1 = _mm256_fmadd_ps(qf3, _mm256_loadu_ps(x_blk + 24), acc1);

        const __m256 scale_v = _mm256_set1_ps(blk.scale);
        total_acc = _mm256_fmadd_ps(scale_v, _mm256_add_ps(acc0, acc1), total_acc);
    }

    float sum = hsum256_ps(total_acc);

    // 32の倍数の残り
    const std::size_t rem = cols - full_blocks * kQuantBlockSize;
    if (rem > 0) {
        const BlockQ8_0& blk = row_blocks[full_blocks];
        const float* x_blk = x_ptr + full_blocks * kQuantBlockSize;
        float block_sum = 0.0f;
        for (std::size_t t = 0; t < rem; ++t) {
            block_sum += static_cast<float>(blk.qs[t]) * x_blk[t];
        }
        sum += blk.scale * block_sum;
    }

    return sum;
}

inline float dot_row_q4_avx2(const BlockQ4_0* row_blocks,
                             std::size_t cols,
                             const float* x_ptr) {
    const std::size_t full_blocks = cols / kQuantBlockSize;
    __m128i mask_low = _mm_set1_epi8(0x0F);
    const __m128i offset_8 = _mm_set1_epi8(8);
    __m256 total_acc = _mm256_setzero_ps();

    for (std::size_t b = 0; b < full_blocks; ++b) {
        const BlockQ4_0& blk = row_blocks[b];
        const float* x_blk = x_ptr + b * kQuantBlockSize;

        //16バイト一括ロード->下位4bit(0..15)と上位4bit(0..15)を展開、-8して符号付化
        const __m128i packed =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs.data()));
        const __m128i lo = _mm_sub_epi8(_mm_and_si128(packed, mask_low), offset_8);
        const __m128i hi = 
            _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask_low), offset_8);
        
        const __m256 qf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
        const __m256 qf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
        const __m256 qf2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
        const __m256 qf3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));

        __m256 acc0 = _mm256_mul_ps(qf0, _mm256_loadu_ps(x_blk + 0));
        __m256 acc1 = _mm256_mul_ps(qf1, _mm256_loadu_ps(x_blk + 8));
        acc0 = _mm256_fmadd_ps(qf2, _mm256_loadu_ps(x_blk + 16), acc0);
        acc1 = _mm256_fmadd_ps(qf3, _mm256_loadu_ps(x_blk + 24), acc1);

        const __m256 scale_v = _mm256_set1_ps(blk.scale);
        total_acc = _mm256_fmadd_ps(scale_v, _mm256_add_ps(acc0, acc1), total_acc);
    }

    float sum = hsum256_ps(total_acc);

    const std::size_t rem = cols - full_blocks * kQuantBlockSize;
    if (rem > 0) {
        const BlockQ4_0& blk = row_blocks[full_blocks];
        const float* x_blk = x_ptr + full_blocks * kQuantBlockSize;
        float block_sum = 0.0f;
        for (std::size_t t = 0; t < kQuantBlockSize / 2; ++t) {
            const std::uint8_t packed = blk.qs[t];
            if (t < rem) {
                const int q_lo = static_cast<int>(packed & 0x0FU) - 8;
                block_sum += static_cast<float>(q_lo) * x_blk[t];
            }
            if (t + kQuantBlockSize / 2 < rem) {
                const int q_hi = static_cast<int>(packed >> 4U) - 8;
                block_sum += static_cast<float>(q_hi) * x_blk[t + kQuantBlockSize / 2];
            }
        }
        sum += blk.scale * block_sum;
    }

    return sum;
}
#endif
} // namespace

QuantizedMatrixQ8 quantize_q8_0(std::size_t m, std::size_t k,
                                std::span<const float> w) {
    assert(w.size() >= m * k);

    const std::size_t bpr = (k + kQuantBlockSize - 1) / kQuantBlockSize;
    QuantizedMatrixQ8 out{.rows=m, .cols=k, .blocks_per_row=bpr, .blocks=std::vector<BlockQ8_0>(m * bpr)};

    for (std::size_t i = 0; i < m; ++i) {
        const float* row = &w[i * k];
        for (std::size_t b = 0; b < bpr; ++b) {
            const std::size_t base = b * kQuantBlockSize;
            const std::size_t len = std::min(kQuantBlockSize, k - base);
            
            float max_abs = 0.0f;
            for (std::size_t t = 0; t < len; ++t) {
                max_abs = std::max(max_abs, std::fabs(row[base + t]));
            }

            const float scale = max_abs / 127.0f;
            const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

            BlockQ8_0 &blk = out.blocks[i * bpr + b];
            blk.scale = scale;
            blk.qs.fill(0);
            for (std::size_t t = 0; t < len; ++t) {
                const int q = std::clamp(
                    static_cast<int>(std::lround(row[base + t] * inv_scale)), -127, 127);
                blk.qs[t] = static_cast<std::int8_t>(q);
            }
        }
    }

    return out;
}

QuantizedMatrixQ4 quantize_q4_0(std::size_t m, std::size_t k,
                                std::span<const float> w) {
    assert(w.size() >= m * k);

    const std::size_t bpr = (k + kQuantBlockSize - 1) / kQuantBlockSize;
    QuantizedMatrixQ4 out{.rows=m, .cols=k, .blocks_per_row=bpr, .blocks=std::vector<BlockQ4_0>(m * bpr)};

    for (std::size_t i = 0; i < m; ++i) {
        const float* row = &w[i * k];
        for (std::size_t b = 0; b < bpr; ++b) {
            const std::size_t base = b * kQuantBlockSize;
            const std::size_t len = std::min(kQuantBlockSize, k - base);
            
            float max_abs = 0.0f;
            for (std::size_t t = 0; t < len; ++t) {
                max_abs = std::max(max_abs, std::fabs(row[base + t]));
            }

            const float scale = max_abs / 7.0f;
            const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

            BlockQ4_0 &blk = out.blocks[i * bpr + b];
            blk.scale = scale;
            blk.qs.fill(0);
            for (std::size_t t = 0; t < kQuantBlockSize / 2; ++t) {
                const float v_lo = (t < len) ? row[base + t] : 0.0f;
                const float v_hi = (t + kQuantBlockSize / 2 < len) ? row[base + t + kQuantBlockSize / 2] : 0.0f;

                const unsigned int q_lo = static_cast<unsigned int>(
                    std::clamp(static_cast<int>(std::lround(v_lo * inv_scale)), -8, 7) + 8);
                const unsigned int q_hi = static_cast<unsigned int>(
                    std::clamp(static_cast<int>(std::lround(v_hi * inv_scale)), -8, 7) + 8);
                
                blk.qs[t] = static_cast<std::uint8_t>((q_hi << 4U) | q_lo);
            }
        }
    }

    return out;
}

void gemv_q8_scalar(const QuantizedMatrixQ8& w,
                    std::span<const float> x,
                    std::span<float> y) {
    assert(x.size() >= w.cols);
    assert(y.size() >= w.rows);

    for (std::size_t i = 0; i < w.rows; ++i) {
        float sum = 0.0f;
        const BlockQ8_0* row_blocks = &w.blocks[i * w.blocks_per_row];
        for (std::size_t b = 0; b < w.blocks_per_row; ++b) {
            const BlockQ8_0& blk = row_blocks[b];
            const std::size_t base = b * kQuantBlockSize;
            const std::size_t len = std::min(kQuantBlockSize, w.cols - base);
            float block_sum = 0.0f;
            for (std::size_t t = 0; t < len; ++t) {
                block_sum += static_cast<float>(blk.qs[t]) * x[base + t];
            }
            sum += blk.scale * block_sum;
        }
        y[i] = sum;
    }
}

void gemv_q8_avx2(const QuantizedMatrixQ8& w,
                    std::span<const float> x,
                    std::span<float> y) {
    assert(x.size() >= w.cols);
    assert(y.size() >= w.rows);

#if defined(__AVX2__) && defined(__FMA__)
    for (std::size_t i = 0; i < w.rows; ++i) {
        y[i] = dot_row_q8_avx2(&w.blocks[i * w.blocks_per_row], w.cols, x.data());
    }
#else
    gemv_q8_scalar(w, x, y);
#endif
}

void gemv_q8_avx2_omp(const QuantizedMatrixQ8& w,
                    std::span<const float> x,
                    std::span<float> y) {
    assert(x.size() >= w.cols);
    assert(y.size() >= w.rows);

#if defined(__AVX2__) && defined(__FMA__)
#pragma omp parallel for schedule(static)
    for(std::size_t i = 0; i < w.rows; ++i) {
        y[i] = dot_row_q8_avx2(&w.blocks[i * w.blocks_per_row], w.cols, x.data());
    }
#else
    gemv_q8_scalar(w, x, y);
#endif
}

void gemv_q4_scalar(const QuantizedMatrixQ4& w,
                    std::span<const float> x,
                    std::span<float> y) {
    assert(x.size() >= w.cols);
    assert(y.size() >= w.rows);

    for (std::size_t i = 0; i < w.rows; ++i) {
        float sum = 0.0f;
        const BlockQ4_0* row_blocks = &w.blocks[i * w.blocks_per_row];
        for (std::size_t b = 0; b < w.blocks_per_row; ++b) {
            const BlockQ4_0& blk = row_blocks[b];
            const std::size_t base = b * kQuantBlockSize;
            const std::size_t len = std::min(kQuantBlockSize, w.cols - base);
            float block_sum = 0.0f;
            for (std::size_t t = 0; t < kQuantBlockSize / 2; ++t) {
                if (t < len) {
                    const int q_lo = static_cast<int>(blk.qs[t] & 0x0FU) - 8;
                    block_sum += static_cast<float>(q_lo) * x[base + t];
                }
                if (t + kQuantBlockSize / 2 < len) {
                    const int q_hi = static_cast<int>(blk.qs[t] >> 4U) - 8;
                    block_sum += static_cast<float>(q_hi) * x[base + t + kQuantBlockSize / 2];
                }
            }
            sum += blk.scale * block_sum;
        }
        y[i] = sum;
    }
}

void gemv_q4_avx2(const QuantizedMatrixQ4& w,
                    std::span<const float> x,
                    std::span<float> y) {
    assert(x.size() >= w.cols);
    assert(y.size() >= w.rows);

#if defined(__AVX2__) && defined(__FMA__)
    for (std::size_t i = 0; i < w.rows; ++i) {
        y[i] = dot_row_q4_avx2(&w.blocks[i * w.blocks_per_row], w.cols, x.data());
    }
#else
    gemv_q4_scalar(w, x, y);
#endif
}

void gemv_q4_avx2_omp(const QuantizedMatrixQ4& w,
                    std::span<const float> x,
                    std::span<float> y) {
    assert(x.size() >= w.cols);
    assert(y.size() >= w.rows);

#if defined(__AVX2__) && defined(__FMA__)
#pragma omp parallel for schedule(static)
    for(std::size_t i = 0; i < w.rows; ++i) {
        y[i] = dot_row_q4_avx2(&w.blocks[i * w.blocks_per_row], w.cols, x.data());
    }
#else
    gemv_q4_scalar(w, x, y);
#endif
}

} // namespace gemm_lab

