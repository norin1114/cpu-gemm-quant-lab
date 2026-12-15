#include "gemm_lab/sgemm.hpp"

#include <algorithm>
#include <cassert>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace gemm_lab {

namespace{

#if defined(__AVX2__) && defined(__FMA__)
// __m256 (float 8個) の総和を1つのfloatに畳み込む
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
#endif

} // namespace

void sgemm_naive(std::size_t m, std::size_t n, std::size_t k,
                 std::span<const float> a, 
                 std::span<const float> b, 
                 std::span<float> c) {
    assert(a.size() >= m * k);
    assert(b.size() >= k * n);
    assert(c.size() >= m * n);

    std::fill(c.begin(), c.begin() + static_cast<std::ptrdiff_t>(m * n), 0.0f);

    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            float sum = 0.0f;
            const std::size_t a_row = i * k;
            for (std::size_t p = 0; p < k; ++p) {
                sum += a[a_row + p] * b[p * n + j];
            }
            c[i * n + j] = sum;
        }
    }
}

void sgemm_ikj(std::size_t m, std::size_t n, std::size_t k,
               std::span<const float> a,
               std::span<const float> b,
               std::span<float> c) {
    assert(a.size() >= m * k);
    assert(b.size() >= k * n);
    assert(c.size() >= m * n);

    std::fill(c.begin(), c.begin() + static_cast<std::ptrdiff_t>(m * n), 0.0f);

    for (std::size_t i = 0; i < m; ++i) {
        const std::size_t a_row = i * k;
        for (std::size_t p = 0; p < k; ++p) {
            const float a_ip = a[a_row + p];
            const std::size_t b_row = p * n;
            const std::size_t c_row = i * n;
            for (std::size_t j = 0; j < n; ++j) {
                c[c_row + j] += a_ip * b[b_row + j];
            }
        }
    }
}

void sgemm_tiled(std::size_t m, std::size_t n, std::size_t k,
                 std::span<const float> a,
                 std::span<const float> b,
                 std::span<float> c) {
    assert(a.size() >= m * k);
    assert(b.size() >= k * n);
    assert(c.size() >= m * n);

    std::fill(c.begin(), c.begin() + static_cast<std::ptrdiff_t>(m * n), 0.0f);

    // 64x64 float ブロック = 16KB
    constexpr std::size_t kBlockM = 64;
    constexpr std::size_t kBlockN = 64;
    constexpr std::size_t kBlockK = 64;

    for (std::size_t ii = 0; ii < m; ii += kBlockM) {
        const std::size_t i_end = std::min(ii + kBlockM, m);
        for (std::size_t pp = 0; pp < k; pp += kBlockK) {
            const std::size_t p_end = std::min(pp + kBlockK, k);
            for (std::size_t jj = 0; jj < n; jj += kBlockN) {
                const std::size_t j_end = std::min(jj + kBlockN, n);
                for (std::size_t i = ii; i < i_end; ++i) {
                    const std::size_t c_row = i * n;
                    for (std::size_t p = pp; p < p_end; ++p) {
                        const float a_ip = a[i * k + p];
                        const std::size_t b_row = p * n;
                        for (std::size_t j = jj; j < j_end; ++j){
                            c[c_row + j] += a_ip * b[b_row + j];
                        }
                    }
                }
            }
        }
    }
}

void sgemm_avx2_omp(std::size_t m, std::size_t n, std::size_t k,
                    std::span<const float> a,
                    std::span<const float> b,
                    std::span<float> c) {
    assert(a.size() >= m * k);
    assert(b.size() >= k * n);
    assert(c.size() >= m * n);

    std::fill(c.begin(), c.begin() + static_cast<std::ptrdiff_t>(m * n), 0.0f);

    constexpr std::size_t kBlockM = 64;
    constexpr std::size_t kBlockN = 64;
    constexpr std::size_t kBlockK = 64;

    //行ブロック(ii)ごとにスレッド分割 -> 出力行列cの書込競合が0
#pragma omp parallel for schedule(static)
    for (std::size_t ii = 0; ii < m; ii += kBlockM) {
        const std::size_t i_end = std::min(ii + kBlockM, m);
        for (std::size_t pp = 0; pp < k; pp += kBlockK) {
            const std::size_t p_end = std::min(pp + kBlockK, k);
            for (std::size_t jj = 0; jj < n; jj += kBlockN) {
                const std::size_t j_end = std::min(jj + kBlockN, n);
#if defined(__AVX2__) && defined(__FMA__)
                std::size_t i = ii;
                // 4行 x 8列のレジスタブロッキング(Cをレジスタに保持し、Bのロードを再利用)
                for (; i + 4 <= i_end; i += 4) {
                    std::size_t j = jj;
                    for (; j + 8 <= j_end; j += 8) {
                        __m256 c0 = _mm256_loadu_ps(&c[(i + 0) * n + j]);
                        __m256 c1 = _mm256_loadu_ps(&c[(i + 1) * n + j]);
                        __m256 c2 = _mm256_loadu_ps(&c[(i + 2) * n + j]);
                        __m256 c3 = _mm256_loadu_ps(&c[(i + 3) * n + j]);

                        for (std::size_t p = pp; p < p_end; ++p) {
                            const __m256 b_vec = _mm256_loadu_ps(&b[p * n + j]);
                            c0 = _mm256_fmadd_ps(_mm256_set1_ps(a[(i + 0) * k + p]), b_vec, c0);
                            c1 = _mm256_fmadd_ps(_mm256_set1_ps(a[(i + 1) * k + p]), b_vec, c1);
                            c2 = _mm256_fmadd_ps(_mm256_set1_ps(a[(i + 2) * k + p]), b_vec, c2);
                            c3 = _mm256_fmadd_ps(_mm256_set1_ps(a[(i + 3) * k + p]), b_vec, c3);
                        }

                        _mm256_storeu_ps(&c[(i + 0) * n + j], c0);
                        _mm256_storeu_ps(&c[(i + 1) * n + j], c1);
                        _mm256_storeu_ps(&c[(i + 2) * n + j], c2);
                        _mm256_storeu_ps(&c[(i + 3) * n + j], c3);
                    }
                    // j方向の端数処理(8未満)
                    for (; j < j_end; ++j) {
                        float s0 = c[(i + 0) * n + j];
                        float s1 = c[(i + 1) * n + j];
                        float s2 = c[(i + 2) * n + j];
                        float s3 = c[(i + 3) * n + j];
                        for (std::size_t p = pp; p < p_end; ++p) {
                            const float b_pj = b[p * n + j];
                            s0 += a[(i + 0) * k + p] * b_pj;
                            s1 += a[(i + 1) * k + p] * b_pj;
                            s2 += a[(i + 2) * k + p] * b_pj;
                            s3 += a[(i + 3) * k + p] * b_pj;
                        }
                        c[(i + 0) * n + j] = s0;
                        c[(i + 1) * n + j] = s1;
                        c[(i + 2) * n + j] = s2;
                        c[(i + 3) * n + j] = s3;
                    }
                }
                // i方向の端数処理
                for (; i < i_end; ++i) {
                    const std::size_t c_row = i * n;
                    for (std::size_t p = pp; p < p_end; ++p) {
                        const float a_ip = a[i * k + p];
                        const std::size_t b_row = p * n;
                        for (std::size_t j = jj; j < j_end; ++j) {
                            c[c_row + j] += a_ip * b[b_row + j];
                        }
                    }
                }
#else
                //非VX2環境向け（一応）
                for (std::size_t i = ii; i < i_end; ++i) {
                    const std::size_t c_row = i * n;
                    for (std::size_t p = pp; p < p_end; ++p) {
                        const float a_ip = a[i * k + p];
                        const std::size_t b_row = p * n;
                        for (std::size_t j = jj; j < j_end; ++j) {
                            c[c_row + j] = a_ip * b[b_row + j];
                        }
                    }
                }
#endif
            }
        }
    }
}

void gemv_fp32(std::size_t m, std::size_t k,
               std::span<const float> w,
               std::span<const float> x,
               std::span<float> y) {
    assert(w.size() >= m * k);
    assert(x.size() >= k);
    assert(y.size() >= m);

    for (std::size_t i = 0; i < m; ++i) {
        float sum = 0.0f;
        const std::size_t w_row = i * k;
        for (std::size_t j = 0; j < k; ++j) {
            sum += w[w_row + j] * x[j];
        }
        y[i] = sum;
    }
}

void gemv_fp32_avx2(std::size_t m, std::size_t k,
                    std::span<const float> w,
                    std::span<const float> x,
                    std::span<float> y) {
    assert(w.size() >= m * k);
    assert(x.size() >= k);
    assert(y.size() >= m);

#if defined(__AVX2__) && defined(__FMA__)
    for (std::size_t i = 0; i < m; ++i) {
        const float* w_ptr = &w[i * k];
        const float* x_ptr = x.data();

        // 2本の独立したアキュムレータでFMAレイテンシを隠蔽
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();

        std::size_t j = 0;
        for (; j + 16 <= k; j += 16) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w_ptr + j), _mm256_loadu_ps(x_ptr + j), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w_ptr + j + 8), _mm256_loadu_ps(x_ptr + j + 8), acc1);
        }
        for (; j + 8 <= k; j += 8) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w_ptr + j), _mm256_loadu_ps(x_ptr + j), acc0);
        }

        float sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
        for (; j < k; ++j) {
            sum += w_ptr[j] * x_ptr[j];
        }
        y[i] = sum;
    }
#else
    gemv_fp32(m, k, w, x, y);
#endif
}

void stream_triad(std::span<const float> x,
                  std::span<const float> y,
                  std::span<float> z,
                  float alpha) {
    const std::size_t n = x.size();
    assert(n == y.size() && n == z.size());

    for (std::size_t i = 0; i < n; ++i) {
        z[i] = x[i] + alpha * y[i];
    }
}

void gemv_fp32_avx2_omp(std::size_t m, std::size_t k,
                       std::span<const float> w,
                       std::span<const float> x,
                       std::span<float> y) {
    assert(w.size() >= m * k);
    assert(x.size() >= k);
    assert(y.size() >= m);

#if defined(__AVX2__) && defined(__FMA__)
#pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < m; ++i) {
        const float* w_ptr = &w[i * k];
        const float* x_ptr = x.data();

        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();

        std::size_t j = 0;
        for (; j + 16 <= k; j += 16) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w_ptr + j), _mm256_loadu_ps(x_ptr + j), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w_ptr + j + 8), _mm256_loadu_ps(x_ptr + j + 8), acc1);
        }
        for (; j + 8 <= k; j += 8) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w_ptr + j), _mm256_loadu_ps(x_ptr + j), acc0);
        }
        float sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
        for (; j < k; ++j) {
            sum += w_ptr[j] * x_ptr[j];
        }
        y[i] = sum;
    }
#else
    gemv_fp32(m, k, w, x, y);
#endif
}

void stream_triad_omp(std::span<const float> x,
                      std::span<const float> y,
                      std::span<float> z,
                      float alpha) {
    const std::size_t n = x.size();
    assert(n == y.size() && n == z.size());
#pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < n; ++i) {
        z[i] = x[i] + alpha * y[i];
    }
}

} // namespace gemm_lab