#include "gemm_lab/sgemm.hpp"

#include <algorithm>
#include <cassert>

namespace gemm_lab {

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

} // namespace gemm_lab