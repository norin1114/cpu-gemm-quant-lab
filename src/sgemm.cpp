#include "gemm_lab/sgemm.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <vector>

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

constexpr std::size_t kMr = 6;
constexpr std::size_t kNr = 16;
constexpr std::size_t kPackBlockM = 48; // 48 * 256 * 4B = 48KiB -> L2
constexpr std::size_t kPackBlockN = 128; // B1パネル16 * 256 * 4B = 16KiB -> L1
constexpr std::size_t kPackBlockK = 256; // 256 * 256 * 4B = 256KiB -> L3

// Aの(mc * kc)をkMr = 6 行ごとの連続パネルへパッキング
void pack_a_block(std::size_t mc, std::size_t kc,
                  const float* a_src, std::size_t lda,
                  float* a_dst) {
    for (std::size_t ir = 0; ir < mc; ir += kMr) {
        const std::size_t mr = std::min(kMr, mc - ir);
        float* dst = a_dst + ir * kc;
        if (mr == kMr) {
            for (std::size_t p = 0; p < kc; ++p) {
                dst[p * kMr + 0] = a_src[(ir + 0) * lda + p];
                dst[p * kMr + 1] = a_src[(ir + 1) * lda + p];
                dst[p * kMr + 2] = a_src[(ir + 2) * lda + p];
                dst[p * kMr + 3] = a_src[(ir + 3) * lda + p];
                dst[p * kMr + 4] = a_src[(ir + 4) * lda + p];
                dst[p * kMr + 5] = a_src[(ir + 5) * lda + p];
            }
        } else {
            for (std::size_t p = 0; p < kc; ++p) {
                for (std::size_t ii = 0; ii < mr; ++ii) {
                    dst[p * kMr + ii] = a_src[(ir + ii) * lda + p];
                }
                for (std::size_t ii = mr; ii < kMr; ++ii) {
                    dst[p * kMr + ii] = 0.0f;
                }
            }
        }
    }
}

// Bの(kc x nr) をkNr = 16 列ごとの連続パネルへパッキング
void pack_b_panel(std::size_t kc, std::size_t nr,
                  const float* b_src, std::size_t ldb,
                  float* b_dst) {
    if (nr == kNr) {
        for (std::size_t p = 0; p < kc; ++p) {
            const float* src_row = b_src + p * ldb;
            float* dst_row = b_dst + p * kNr;
            std::copy_n(src_row, nr, dst_row);
        }
    } else {
        for (std::size_t p = 0; p < kc; ++p) {
            const float* src_row = b_src + p * ldb;
            float* dst_row = b_dst + p * kNr;
            std::copy_n(src_row, nr, dst_row);
            std::fill(dst_row + static_cast<std::ptrdiff_t>(nr),
                      dst_row + static_cast<std::ptrdiff_t>(kNr), 0.0f);
        }
    }
}

#if defined(__AVX2__) && defined(__FMA__)
inline void add_store_row16(float* c_row, __m256 v0, __m256 v1) {
    _mm256_storeu_ps(c_row + 0, _mm256_add_ps(_mm256_loadu_ps(c_row + 0), v0));
    _mm256_storeu_ps(c_row + 8, _mm256_add_ps(_mm256_loadu_ps(c_row + 8), v1));
}
#endif

// 6x16 マイクロカーネル：C[0..mr, 0..nr] += packed_a(mr x kc) * packed_b(kc x nr)
void microkernel_6x16(std::size_t mr, std::size_t nr, std::size_t kc,
                      const float* ap, const float* bp, 
                      float* c_ptr, std::size_t ldc) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 c00 = _mm256_setzero_ps();
    __m256 c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps();
    __m256 c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps();
    __m256 c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps();
    __m256 c31 = _mm256_setzero_ps();
    __m256 c40 = _mm256_setzero_ps();
    __m256 c41 = _mm256_setzero_ps();
    __m256 c50 = _mm256_setzero_ps();
    __m256 c51 = _mm256_setzero_ps();

    for (std::size_t p = 0; p < kc; ++p) {
        const __m256 b0 = _mm256_loadu_ps(bp + 0);
        const __m256 b1 = _mm256_loadu_ps(bp + 8);

        __m256 a_v = _mm256_set1_ps(ap[0]);
        c00 = _mm256_fmadd_ps(a_v, b0, c00);
        c01 = _mm256_fmadd_ps(a_v, b1, c01);

        a_v = _mm256_set1_ps(ap[1]);
        c10 = _mm256_fmadd_ps(a_v, b0, c10);
        c11 = _mm256_fmadd_ps(a_v, b1, c11);

        a_v = _mm256_set1_ps(ap[2]);
        c20 = _mm256_fmadd_ps(a_v, b0, c20);
        c21 = _mm256_fmadd_ps(a_v, b1, c21);

        a_v = _mm256_set1_ps(ap[3]);
        c30 = _mm256_fmadd_ps(a_v, b0, c30);
        c31 = _mm256_fmadd_ps(a_v, b1, c31);

        a_v = _mm256_set1_ps(ap[4]);
        c40 = _mm256_fmadd_ps(a_v, b0, c40);
        c41 = _mm256_fmadd_ps(a_v, b1, c41);

        a_v = _mm256_set1_ps(ap[5]);
        c50 = _mm256_fmadd_ps(a_v, b0, c50);
        c51 = _mm256_fmadd_ps(a_v, b1, c51);

        ap += kMr;
        bp += kNr;
    }

    if (mr == kMr && nr == kNr) {
        add_store_row16(c_ptr + 0 * ldc, c00, c01);
        add_store_row16(c_ptr + 1 * ldc, c10, c11);
        add_store_row16(c_ptr + 2 * ldc, c20, c21);
        add_store_row16(c_ptr + 3 * ldc, c30, c31);
        add_store_row16(c_ptr + 4 * ldc, c40, c41);
        add_store_row16(c_ptr + 5 * ldc, c50, c51);
    } else {
        alignas(32) std::array<float, kMr * kNr> tmp{};
        _mm256_storeu_ps(&tmp[0 * kNr + 0], c00);
        _mm256_storeu_ps(&tmp[0 * kNr + 8], c01);
        _mm256_storeu_ps(&tmp[1 * kNr + 0], c10);
        _mm256_storeu_ps(&tmp[1 * kNr + 8], c11);
        _mm256_storeu_ps(&tmp[2 * kNr + 0], c20);
        _mm256_storeu_ps(&tmp[2 * kNr + 8], c21);
        _mm256_storeu_ps(&tmp[3 * kNr + 0], c30);
        _mm256_storeu_ps(&tmp[3 * kNr + 8], c31);
        _mm256_storeu_ps(&tmp[4 * kNr + 0], c40);
        _mm256_storeu_ps(&tmp[4 * kNr + 8], c41);
        _mm256_storeu_ps(&tmp[5 * kNr + 0], c50);
        _mm256_storeu_ps(&tmp[5 * kNr + 8], c51);

        for (std::size_t ii = 0; ii < mr; ++ii) {
            for (std::size_t jj = 0; jj < nr; ++jj) {
                c_ptr[ii * ldc + jj] += tmp[ii * kNr + jj];
            }
        }
    }
#else
    for (std::size_t p = 0; p < kc; ++p) {
        for (std::size_t ii = 0; ii < mr; ++ii) {
            const float a_ip = ap[ii * kc + p];
            for (std::size_t jj = 0; jj < nr; ++jj) {
                c_ptr[ii * ldc + jj] += a_ip * bp[p * nr + jj];
            }
        }
    }
#endif
}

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

void sgemm_packed_avx2_omp(std::size_t m, std::size_t n, std::size_t k,
                      std::span<const float> a,
                      std::span<const float> b,
                      std::span<float> c) {
    assert(a.size() >= m * k);
    assert(b.size() >= k * n);
    assert(c.size() >= m * n);

    std::fill(c.begin(), c.begin() + static_cast<ptrdiff_t>(m * n), 0.0f);

    // Bのパック領域は全スレッド共有
    std::vector<float> packed_b(kPackBlockK * kPackBlockN);

#pragma omp parallel
    {
        // Aのパック領域は各スレッド専用(48KiB, L2)
        std::vector<float> packed_a(kPackBlockM * kPackBlockK);

        for (std::size_t jc = 0; jc < n; jc += kPackBlockN) { // Bの列のパッキング=Cの列
            const std::size_t nc = std::min(kPackBlockN, n - jc);
            const std::size_t num_b_panels = (nc + kNr - 1) / kNr;

            for (std::size_t pc = 0; pc < k; pc += kPackBlockK) { // Bの行のパッキング=Aの列
                const std::size_t kc = std::min(kPackBlockK, k - pc);

                // Bをパッキング
#pragma omp for schedule(static)
                for (std::size_t panel = 0; panel < num_b_panels; ++panel) {  // Bのパッキング内のパネル
                    const std::size_t j0 = panel * kNr;
                    const std::size_t nr = std::min(kNr, nc - j0);
                    pack_b_panel(kc, nr, &b[pc * n + (jc + j0)], n, &packed_b[panel * kc * kNr]);
                }

                // M 方向ブロックを計算
#pragma omp for schedule(static)
                for (std::size_t ic = 0; ic < m; ic += kPackBlockM) { // Aの行のパッキング=Cの行
                    const std::size_t mc = std::min(kPackBlockM, m - ic);
                    pack_a_block(mc, kc, &a[ic * k + pc], k, packed_a.data());
                    
                    for (std::size_t panel = 0; panel < num_b_panels; ++panel) { // Bのパッキング内のパネル
                        const std::size_t jr = panel * kNr;
                        const std::size_t nr = std::min(kNr, nc - jr);
                        const float* bp = &packed_b[panel * kc * kNr];

                        for (std::size_t ir = 0; ir < mc; ir += kMr) { // パネル内のマイクロカーネル
                            const std::size_t mr = std::min(kMr, mc - ir);
                            const float* ap = &packed_a[ir * kc];
                            microkernel_6x16(mr, nr, kc, ap, bp, &c[(ic + ir) * n + (jc + jr)], n);
                        }
                    }
                }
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