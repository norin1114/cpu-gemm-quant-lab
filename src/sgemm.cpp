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
            for (std::size_t p = 0; p < k; ++p) {
                sum += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = sum;
        }
    }
}

} // namespace gemm_lab