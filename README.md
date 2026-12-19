# cpu-gemm-quant-lab

[![CI](https://github.com/norin1114/cpu-gemm-quant-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/norin1114/cpu-gemm-quant-lab/actions/workflows/ci.yml)

A C++20 CPU optimization projct studying the two main bottlenecks in LLM inference: compute-bound FP32 SGEMM (Prefill) and memory-bandwidth-bound quantized GEMV (Decode). Implementations are evaluated with Roofline analysis, GoogleTest, ASab/UBSan, and Numpy/OpenBLAS baselines.

### Highlights
- **SGEMM (`N=1000`, 4 threads):** Reached **117.30 GFLOP/s** (**92.9% of OpenBLAS 4T**) via BLIS-style A/B packing, a 6×16 AVX2/FMA micro-kernel, and 3-level cache blocking.
- **4KiB Cache-Conflict Mitigation (`N=1024`):** Packing lifted throughput by **1.79×** over non-packed AVX2+OpenMP (58.21 → 104.18 GFLOP/s) and reduced the `N=1000` vs. `1024` drop from -31% to -11%.
- **Breaking the FP32 GEMV Bandwidth Wall (`4096 × 4096`, 4 threads):** Block-symmetric **Q8_0** (36B /32 elems) and **Q4_0** (20B / 32elems) AVX2+OpenMP kernels achieved **30.1 GFLOP/s** and **32.2 GFLOP/s**-over 3.0× faster than OpenBLAS FP32 (10.5 GFLOP/s).
- **Build, Testing & CI:** CMake Presets (`release`, `debug`, `asan`), strict warnings (`-Wall -Wextra -Wpedantic -Wshadow -Wconversion`), GoogleTest non-power-of-two edge tests, and GitHub Actions CI (`clang-format` + Release + ASan/UBSan).

<p align="center">
  <img src="docs/optimization_ladder.png" alt="Optimization Ladder" width="95%">
</p>
<p align="center">
  <img src="docs/roofline.png" alt="Roofline Analysis" width="85%">
</p>

---

## Benchmarks

### Test Environment
- **CPU:** Intel(R) Core(TM) i7-8565U (4 physical cores / 8 threads, AVX2 + FMA)
- **Cache Hierarchy:** L1d `32KiB` / core, L2 `256KiB` / core, L3 `8 MiB` shared
- **Empirical DRAM Bandwidth (`B_peak`):** `~21.0 GB/s` (STREAM Triad OMP RFO-adjusted / FP32 GEMV 4T)
- **OS / Runtime:** Ubuntu 24.04.4 LTS on WSL2
- **Compiler & Flags:** `g++ 13.3.0`, `-O3 -march=native -DNDEBUG -fopenmp` (C++20)
- **Reference BLAS:** NumPy/OpenBLAS(`0.3.34.237.2`)
- **Measurement Protocol:** Google Benchmark median of 5 repetitions with warm-up (`0.2s`), random interleaving, `DoNotOptimize` / `ClobberMemory`, pinned to 4 threads (`OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_PLACES=cores`).

### 1. Compute-Bound Kernel: FP32 SGEMM (`C = A × B`)

| Size `N` | `i-k-j` (1T) | Tiled 64×64 (1T) | 4×8 AVX2+OMP (4T) | **Packed 6×16 AVX2+OMP (4T)** | OpenBLAS (4T) | Packed vs. 4×8 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **256** | 15.71 GFLOP/s (2.14 ms) | 10.09 GFLOP/s (3.32 ms) | 67.15 GFLOP/s (0.500 ms) | **85.10 GFLOP/s (0.394 ms)** | 131.09 GFLOP/s (0.256 ms) | 1.27× |
| **512** | 10.62 GFLOP/s (25.3 ms) | 11.57 GFLOP/s (23.2 ms) | 70.43 GFLOP/s (3.81 ms) | **114.19 GFLOP/s (2.35 ms)** | 109.96 GFLOP/s (2.44 ms) | 1.62× |
| **1000** | 11.43 GFLOP/s (175 ms) | 14.88 GFLOP/s (134 ms) | 83.84 GFLOP/s (23.9 ms) | **117.30 GFLOP/s (17.1 ms)** | 126.27 GFLOP/s (15.8 ms) | 1.40× |
| **1024** | 11.13 GFLOP/s (193 ms) | 7.64 GFLOP/s (281 ms) | 58.21 GFLOP/s (36.9 ms) | **104.18 GFLOP/s (20.6 ms)** | 135.26 GFLOP/s (15.9 ms) | **1.79×** |

*(Baseline `sgemm_naive` `i-j-k` at `N = 512`: `0.895 GFLOP/s (294 ms)` → `sgemm_packed_avx2_omp` achieves **~128×** speedup, and even slightly outperforms OpenBLAS at `N = 512`.)*

### 2. Bandwidth-Bound Kernel: Quantized GEMV (`y = W × x`, `4096 × 4096`)

| Kernel | Weight Storage | Arithmetic Intensity | Latency (ms) | Effective GFLOP/s | Effective Bandwidth | vs. FP32 AVX2 4T |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `gemv_fp32` (Naive, 1T) | 4.000 B/elem | 0.50 FLOP/B | 25.5 ms | 1.32 | 2.63 GB/s | — |
| `gemv_fp32_avx2` (1T) | 4.000 B/elem | 0.50 FLOP/B | 5.91 ms | 5.68 | 11.36 GB/s | — |
| `gemv_fp32_avx2_omp` (4T) | 4.000 B/elem | 0.50 FLOP/B | 3.32 ms | 10.11 | 20.22 GB/s | 1.00× |
| OpenBLAS FP32 (4T) | 4.000 B/elem | 0.50 FLOP/B | 3.19 ms | 10.51 | 21.02 GB/s | 1.04× |
| **`gemv_q8_avx2_omp` (4T)** | **1.125 B/elem** | **1.78 FLOP/B** | **1.11 ms** | **30.10** | **16.96 GB/s** | **2.98×** |
| **`gemv_q4_avx2_omp` (4T)** | **0.625 B/elem** | **3.20 FLOP/B** | **1.04 ms** | **32.19** | **10.09 GB/s** | **3.18×** |

*(1T scalar vs. explicit AVX2: `gemv_q8_scalar` `2.02` → `gemv_q8_avx2` `18.09 GFLOP/s` (**9.0×**); `gemv_q4_scalar` `1.94` → `gemv_q4_avx2` `18.55 GFLOP/s` (**9.6×**). Empirical DRAM ceiling via `BM_StreamTriadOmp`: `15.35 GB/s` nominal ≈ `20.5 GB/s` RFO-adjusted.)*

---

## Performance Analysis

1. **Loop Reordering (`i-j-k` → `i-k-j`):** Eliminates strided column reads on matrix `B`, enabling stride-1 cache-line access and compiler auto-vectorization.
2. **Removing `vaddss` Serialization in FP32 GEMV:** Disassembly (`objdump -d -M intel`) of naive `gemv_fp32` revealed a serial chain of 8 scalar `vaddss` instructions due to strict IEEE-754 floating-point associativity. Using two independent AVX2 FMA accumulators (`_mm256_fmadd_ps`) removed the dependency stall and pushed FP32 GEMV up to the DRAM bandwidth ceiling.
3. **BLIS-Style Packing + 6×16 Micro-Kernel (`sgemm_packed_avx2_omp`):**
   - **L1d 4 KiB Set Associativity Conflict:** On an 8-way 32 KiB L1d cache, a stride of `N=1024` floats (`4096B`) maps consecutive rows to the same cache set, causing a -31% drop in the non-packed 4×8 kernel (`83.84 → 58.21 GFLOP/s`). Repacking `A` (`MC=48, KC=256`, 48KiB in L2) and `B` (`NC=256, KC=256`, 16 KiB per micro-panel in L1d) into contiguous panels with zero-padded edges eliminated inner-loop conflict misses (`104.18 GFLOP/s`, +79%). The remaining ~11% gap vs. `N = 1000` stems from strided source reads in `pack_a_block` and strided write-backs in `add_store_row16`.
   - **Hiding FMA Latency:** Upgrading from a 4×8 (4 YMM accumulators) to a 6×16 (12 YMM accumulators) micro-kernel kept dual-issue FMA pipelines saturated, lifting `N=1000` from `83.84` to `117.30 GFLOP/s` (92.9% of OpenBLAS).
4. **Roofline Shift & Dequantization Bottleneck in Q4_0 GEMV:**
   - Because FP32 GEMV has an arithmetic intensity of only `0.50 FLOP/B`, both our AVX2+OMP kernel (`10.1 GFLOP/s`) and OpenBLAS (`10.5 GFLOP/s`) are pinned to the `~21GB/s` DRAM roof.
   - **Q8_0** (`float scale + int8_t[32]`) shrinks weight traffic by `3.56×`, shifting arithmetic intensity right to `1.78 FLOP/B` and tracking closely along the DRAM ceiling (`30.1 GFLOP/s`).
   - **Q4_0** (`float scale + uint8_t[16]`, split-packed low/high nibbles matching `llama.cpp` Q4_0 layout to avoid byte shuffles) further shifts arithmetic intensity to `3.20 FLOP/B`, yet throughput plateaus at `32.2 GFLOP/s` --visibly detaching from the DRAM roof on the Roofline plot. This suggests that once 4-bit compression shrinks traffic sufficiently, **in-register nibble unpacking and `int8 → int32 → fp32` conversion overhead** begins replacing DRAM bandwidth as the dominant bottleneck.

---

## Correctness & Memory Safety

All kernels are verified automatically in CI under both **Release** and **AddressSanitizer + UndefinedBehaviorSanitizer (`asan`):**

- **SGEMM Verification (`tests/test_sgemm.cpp`):** Validated against `sgemm_naive` (`EXPECT_NEAR`, `1e-3f`) across non-square and prime dimensions (`67×53×71`, `131×127×137`, and `103×269×277` crossing all `MC=48, KC=256, NC=256, MR=6, NR=16` boundaries).
- **Quantized GEMV Verification (`tests/test_quant_gemv.cpp`):**
 - Consistent outputs (within `1e-3f`) across scalar, AVX2, and AVX2+OMP kernels on non-multiple-of-32 dimensions (`73×157`), including all-zero row corner cases (`scale == 0`, no `NaN`).
 - Accuracy vs. FP32 reference: cosine similarity **`>0.9999`**(Q8_0) and **`>0.99`**(Q4_0).
- **Portability & UB Prevention:** All AVX2/FMA paths guard behind `#if defined(__AVX2__) && defined(__FMA__)` with scalar fallbacks; Q4_0 uses unsigned `+8` biased storage(`0..15`) to avoid undefined signed bit-shifts under UBSan.

---

## Quick Start & Reproduce

### Prerequisites
- Linux / WSL2 with a C++20 compiler (`g++` or `clang++`), `cmake >= 3.20`, `ninja-build`, and OpenMP.
- Optional: `python3`, `numpy`, `matplotlib`, `clang-format`

### 1. Build & Run Alll Unit Tests (Release + ASan/UBSan)
```bash
git clone https://github.com/norin1114/cpu-gemm-quant-lab.git
cd cpu-gemm-quant-lab

# Release build & unit tests
cmake --preset release && cmake --build --preset release && ctest --preset release --output-on-failure

# Memory & UB safety check (ASan + UBSan)
cmake --preset asan && cmake --build --preset asan && ctest --preset asan --output-on-failure
```
(Note: On some Linux/WSL2 kernels with high-entropy ASLR, run ASan tests with `setarch $(uname -m) -R ctest --preset asan --output-on-failure`.)

### 2. Run Benchmarks & Regenerate Roofline Plots
```bash
mkdir -p results

# 4-thread SGEMM + Quantized GEMV benchmarks
OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_PLACES=cores \
./build/release/bench_gemm \
  --benchmark_repetitions=5 \
  --benchmark_min_warmup_time=0.2 \
  --benchmark_enable_random_interleaving=true \
  --benchmark_report_aggregates_only=true \
  --benchmark_out=results/bench_all_4t.json \
  --benchmark_out_format=json

# Optional: NumPy / OpenBLAS reference
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 scripts/bench_numpy.py

# Regenerate docs/roofline.png and docs/optimization_ladder.png
python3 scripts/plot_roofline.py --cores 4 --ghz 2.5 --peak-bw 21.0 --openblas-sgemm 126.3 --openblas-gemv 10.51
```

## Architecture & Optimization Ladder
### Directory tree:
```
.
├── include/gemm_lab/
│   ├── sgemm.hpp          # SGEMM (naive, ikj, tiled, 4x8, packed 6x16), FP32 GEMV, STREAM Triad
│   └── quant_gemv.hpp     # BlockQ8_0 (36 B) / BlockQ4_0 (20 B) layouts & quantized GEMV APIs
├── src/
│   ├── sgemm.cpp          # Cache blocking, A/B packing, 6x16 AVX2/FMA micro-kernel, OpenMP
│   └── quant_gemv.cpp     # Block quantizers & split-packed Q4_0 / Q8_0 AVX2/FMA kernels
├── tests/                 # GoogleTest suites (edge/prime dimensions, zero-scale, cosine accuracy)
├── benchmarks/            # Google Benchmark harness (GFLOP/s & GB/s counters)
├── scripts/               # OpenBLAS comparison (bench_numpy.py) & Roofline plotter (plot_roofline.py)
├── docs/                  # Generated Roofline & optimization-ladder charts
├── CMakePresets.json      # release / debug / asan presets
└── .github/workflows/ci.yml
```

|Stage|Milestone|Focus|
|---|---|---|
Step 1|CMake + GoogleTest + ASan + CI + Naive SGEMM|Reproducible build & correctness baseline
Step 2|sgemm_ikj + gemv_fp32 + stream_triad + Google Benchmark|Stride-1 access & empirical bandwidth baseline
Step 3–4|sgemm_tiled + 4×8 sgemm_avx2_omp + gemv_fp32_avx2 + OpenBLAS|Cache tiling, explicit SIMD, OpenMP, objdump verification
Step 5|Block-symmetric Q8_0 & Q4_0 GEMV (Scalar / AVX2 / AVX2+OMP)|Breaking the FP32 DRAM bandwidth ceiling
Step 6|BLIS-style sgemm_packed_avx2_omp (6×16 micro-kernel)|Mitigating 4 KiB L1d conflicts & hiding FMA latency
Step 7|Roofline / Ladder visualization + clang-format CI|Quantitative bottleneck diagnosis & code hygiene

## References

- S. Williams, A. Waterman, and D. Patterson, *"Roofline: An Insightful Visual Performance Model for Multicore Architectures,"* Communications of the ACM, 2009.
- F. G. Van Zee and R. A. van de Geijn, *"BLIS: A Framework for Rapidly Instantiating BLAS Functionality,"* ACM TOMS, 2015.
- J. D. McCalpin, *"STREAM: Sustainable Memory Bandwidth in High Performance Computers."*
- `llama.cpp` / `ggml` — Block-symmetric quantization layouts (`Q8_0`, `Q4_0`).
- S. Boehm, *"Fast Multidimensional Matrix Multiplication on CPU from Scratch,"* `https://siboehm.com/articles/22/Fast-MMM-on-CPU`.