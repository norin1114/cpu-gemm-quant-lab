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
} // namespace gemm_lab