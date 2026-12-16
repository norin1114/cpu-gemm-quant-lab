#include "gemm_lab/sgemm.hpp"
#include "gemm_lab/quant_gemv.hpp"

#include <benchmark/benchmark.h>

#include <cstddef>
#include <random>
#include <vector>

namespace {

std::vector<float> make_random_vector(std::size_t size, unsigned int seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> data(size);
    for (float& v : data) {
        v= dist(rng);
    }
    return data;
}

void BM_SgemmNaive(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto a = make_random_vector(n * n, 1);
    const auto b= make_random_vector(n * n, 2);
    std::vector<float> c(n * n, 0.0f);

    for (auto _ : state) {
        gemm_lab::sgemm_naive(n, n, n, a, b, c);
        benchmark::DoNotOptimize(c.data());
        benchmark::ClobberMemory();
    }

    const double flops = 2.0 * static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n);
    state.counters["GFLOP/s"] = benchmark::Counter(
        flops * 1e-9, benchmark::Counter::kIsIterationInvariantRate);
}

void BM_SgemmIkj(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto a = make_random_vector(n * n, 1);
    const auto b = make_random_vector(n * n, 2);
    std::vector<float> c(n * n, 0.0f);

    for (auto _ : state) {
        gemm_lab::sgemm_ikj(n, n, n, a, b, c);
        benchmark::DoNotOptimize(c.data());
        benchmark::ClobberMemory();
    }

    const double flops = 2.0 * static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n);
    state.counters["GFLOP/s"] = benchmark::Counter(
        flops * 1e-9, benchmark::Counter::kIsIterationInvariantRate);
}

void BM_GemvFp32(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto w = make_random_vector(n * n, 3);
    const auto x = make_random_vector(n, 4);
    std::vector<float> y(n, 0.0f);

    for (auto _ : state) {
        gemm_lab::gemv_fp32(n, n, w, x, y);
        benchmark::DoNotOptimize(y.data());
        benchmark::ClobberMemory();
    }

    const double flops = 2.0 * static_cast<double>(n) * static_cast<double>(n);
    const double bytes = 
        static_cast<double>(n * n + 2 * n) * static_cast<double>(sizeof(float));
    state.counters["GFLOP/s"] = benchmark::Counter(
        flops * 1e-9, benchmark::Counter::kIsIterationInvariantRate);
    state.counters["GB/s"] = benchmark::Counter(
        bytes * 1e-9, benchmark::Counter::kIsIterationInvariantRate);
}

void BM_StreamTriad(benchmark::State& state) {
    const std::size_t n = 16 * 1024 * 1024;
    const auto x = make_random_vector(n, 5);
    const auto y = make_random_vector(n, 6);
    std::vector<float> z(n, 0.0f);

    for (auto _ : state) {
        gemm_lab::stream_triad(x, y, z, 2.5f);
        benchmark::DoNotOptimize(z.data());
        benchmark::ClobberMemory();
    }

    // STREAM標準定義: 2回読込(x, y) + 1回書込 (z) = 3配列分の転送量
    const double bytes = 3.0 * static_cast<double>(n) * sizeof(float);
    state.counters["GB/s"] = benchmark::Counter(
        bytes * 1e-9, benchmark::Counter::kIsIterationInvariantRate);
}

void BM_SgemmTiled(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto a = make_random_vector(n * n, 1);
    const auto b = make_random_vector(n * n, 2);
    std::vector<float> c(n * n, 0.0f);

    for (auto _ : state) {
        gemm_lab::sgemm_tiled(n, n, n, a, b, c);
        benchmark::DoNotOptimize(c.data());
        benchmark::ClobberMemory();
    }

    const double flops = 2.0 * static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n);
    state.counters["GFLOP/s"] = benchmark::Counter(
        flops * 1e-9, benchmark::Counter::kIsIterationInvariantRate);
}

void BM_SgemmAvx2Omp(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto a = make_random_vector(n * n, 1);
    const auto b = make_random_vector(n * n, 2);
    std::vector<float> c(n * n, 0.0f);

    for (auto _ : state) {
        gemm_lab::sgemm_avx2_omp(n, n, n, a, b, c);
        benchmark::DoNotOptimize(c.data());
        benchmark::ClobberMemory();
    }

    const double flops = 2.0 * static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n);
    state.counters["GFLOP/s"] = benchmark::Counter(
        flops * 1e-9, benchmark::Counter::kIsIterationInvariantRate);
}

void BM_SgemmPackedAvx2Omp(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto a = make_random_vector(n * n, 1);
    const auto b = make_random_vector(n * n, 2);
    std::vector<float> c(n * n, 0.0f);

    for (auto _ : state) {
        gemm_lab::sgemm_packed_avx2_omp(n, n, n, a, b, c);
        benchmark::DoNotOptimize(c.data());
        benchmark::ClobberMemory();
    }

    const double flops = 2.0 * static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n);
    state.counters["GFLOP/s"] = benchmark::Counter(
        flops * 1e-9, benchmark::Counter::kIsIterationInvariantRate);
}

void BM_GemvFp32Avx2(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto w = make_random_vector(n * n, 3);
    const auto x = make_random_vector(n, 4);
    std::vector<float> y(n, 0.0f);

    for (auto _ : state) {
        gemm_lab::gemv_fp32_avx2(n, n, w, x, y);
        benchmark::DoNotOptimize(y.data());
        benchmark::ClobberMemory();
    }

    const double flops = 2.0 * static_cast<double>(n) * static_cast<double>(n);
    const double bytes = static_cast<double>(n * n + 2 * n) * static_cast<double>(sizeof(float));
    state.counters["GFLOP/s"] = benchmark::Counter(
        flops * 1e-9, benchmark::Counter::kIsIterationInvariantRate);
    state.counters["GB/s"] = benchmark::Counter(
        bytes * 1e-9, benchmark::Counter::kIsIterationInvariantRate);
}

void BM_GemvFp32Avx2Omp(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto w = make_random_vector(n * n, 3);
    const auto x = make_random_vector(n, 4);
    std::vector<float> y(n, 0.0f);

    for (auto _ : state) {
        gemm_lab::gemv_fp32_avx2_omp(n, n, w, x, y);
        benchmark::DoNotOptimize(y.data());
        benchmark::ClobberMemory();
    }

    const double flops = 2.0 * static_cast<double>(n) * static_cast<double>(n);
    const double bytes = static_cast<double>(n * n + 2 * n) * static_cast<double>(sizeof(float));
    state.counters["GFLOP/s"] = benchmark::Counter(
        flops * 1e-9, benchmark::Counter::kIsIterationInvariantRate);
    state.counters["GB/s"] = benchmark::Counter(
        bytes * 1e-9, benchmark::Counter::kIsIterationInvariantRate);
}

template <auto Fn>
void BM_GemvQ8Impl(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto w_fp32 = make_random_vector(n * n, 3);
    const auto w_q8 = gemm_lab::quantize_q8_0(n, n, w_fp32);
    const auto x = make_random_vector(n, 4);
    std::vector<float> y(n, 0.0f);

    for (auto _ : state) {
        Fn(w_q8, x, y);
        benchmark::DoNotOptimize(y.data());
        benchmark::ClobberMemory();
    }

    const double flops = 2.0 * static_cast<double>(n) * static_cast<double>(n);
    const double bytes = static_cast<double>(w_q8.blocks.size() * sizeof(gemm_lab::BlockQ8_0) + 2 * n * sizeof(float));
    state.counters["GFLOP/s"] = benchmark::Counter(
        flops * 1e-9, benchmark::Counter::kIsIterationInvariantRate);
    state.counters["GB/s"] = benchmark::Counter(
        bytes * 1e-9, benchmark::Counter::kIsIterationInvariantRate);
}

template <auto Fn>
void BM_GemvQ4Impl(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto w_fp32 = make_random_vector(n * n, 3);
    const auto w_q4 = gemm_lab::quantize_q4_0(n, n, w_fp32);
    const auto x = make_random_vector(n, 4);
    std::vector<float> y(n, 0.0f);

    for (auto _ : state) {
        Fn(w_q4, x, y);
        benchmark::DoNotOptimize(y.data());
        benchmark::ClobberMemory();
    }

    const double flops = 2.0 * static_cast<double>(n) * static_cast<double>(n);
    const double bytes = static_cast<double>(w_q4.blocks.size() * sizeof(gemm_lab::BlockQ4_0) + 2 * n * sizeof(float));
    state.counters["GFLOP/s"] = benchmark::Counter(
        flops * 1e-9, benchmark::Counter::kIsIterationInvariantRate);
    state.counters["GB/s"] = benchmark::Counter(
        bytes * 1e-9, benchmark::Counter::kIsIterationInvariantRate);
}

void BM_StreamTriadOmp(benchmark::State& state) {
    const std::size_t n = 16 * 1024 * 1024;
    const auto x = make_random_vector(n, 5);
    const auto y = make_random_vector(n, 6);
    std::vector<float> z(n, 0.0f);

    for (auto _ : state) {
        gemm_lab::stream_triad_omp(x, y, z, 2.5f);
        benchmark::DoNotOptimize(z.data());
        benchmark::ClobberMemory();
    }

    // STREAM標準定義: 2回読込(x, y) + 1回書込 (z) = 3配列分の転送量
    const double bytes = 3.0 * static_cast<double>(n) * sizeof(float);
    state.counters["GB/s"] = benchmark::Counter(
        bytes * 1e-9, benchmark::Counter::kIsIterationInvariantRate);
}


BENCHMARK(BM_SgemmNaive)->Arg(256)->Arg(512)->Arg(1000)->Arg(1024)->Unit(benchmark::kMillisecond)->UseRealTime();
BENCHMARK(BM_SgemmIkj)->Arg(256)->Arg(512)->Arg(1000)->Arg(1024)->Unit(benchmark::kMillisecond)->UseRealTime();
BENCHMARK(BM_SgemmTiled)->Arg(256)->Arg(512)->Arg(1000)->Arg(1024)->Unit(benchmark::kMillisecond)->UseRealTime();
BENCHMARK(BM_SgemmAvx2Omp)->Arg(256)->Arg(512)->Arg(1000)->Arg(1024)->Unit(benchmark::kMillisecond)->UseRealTime();
BENCHMARK(BM_SgemmPackedAvx2Omp)->Arg(256)->Arg(512)->Arg(1000)->Arg(1024)->Unit(benchmark::kMillisecond)->UseRealTime();
BENCHMARK(BM_GemvFp32)->Arg(4096)->Unit(benchmark::kMillisecond)->UseRealTime();
BENCHMARK(BM_GemvFp32Avx2)->Arg(4096)->Unit(benchmark::kMillisecond)->UseRealTime();
BENCHMARK(BM_StreamTriad)->Unit(benchmark::kMillisecond)->UseRealTime();
BENCHMARK(BM_GemvFp32Avx2Omp)->Arg(4096)->Unit(benchmark::kMillisecond)->UseRealTime();
BENCHMARK_TEMPLATE(BM_GemvQ8Impl, gemm_lab::gemv_q8_scalar)->Name("BM_GemvQ8Scalar")->Arg(4096)->Unit(benchmark::kMillisecond)->UseRealTime();
BENCHMARK_TEMPLATE(BM_GemvQ8Impl, gemm_lab::gemv_q8_avx2)->Name("BM_GemvQ8Avx2")->Arg(4096)->Unit(benchmark::kMillisecond)->UseRealTime();
BENCHMARK_TEMPLATE(BM_GemvQ8Impl, gemm_lab::gemv_q8_avx2_omp)->Name("BM_GemvQ8Avx2Omp")->Arg(4096)->Unit(benchmark::kMillisecond)->UseRealTime();
BENCHMARK_TEMPLATE(BM_GemvQ4Impl, gemm_lab::gemv_q4_scalar)->Name("BM_GemvQ4Scalar")->Arg(4096)->Unit(benchmark::kMillisecond)->UseRealTime();
BENCHMARK_TEMPLATE(BM_GemvQ4Impl, gemm_lab::gemv_q4_avx2)->Name("BM_GemvQ4Avx2")->Arg(4096)->Unit(benchmark::kMillisecond)->UseRealTime();
BENCHMARK_TEMPLATE(BM_GemvQ4Impl, gemm_lab::gemv_q4_avx2_omp)->Name("BM_GemvQ4Avx2Omp")->Arg(4096)->Unit(benchmark::kMillisecond)->UseRealTime();
BENCHMARK(BM_StreamTriadOmp)->Unit(benchmark::kMillisecond)->UseRealTime();

} // namespace

BENCHMARK_MAIN();