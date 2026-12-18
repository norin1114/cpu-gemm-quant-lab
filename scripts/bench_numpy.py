#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
# ]
# ///
import time
import statistics
import numpy as np

def bench_sgemm(n: int, warmup: int = 3, repeats: int = 15) -> tuple[float, float]:
    rng = np.random.default_rng(1)
    a = rng.uniform(-1.0, 1.0, size=(n, n)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, size=(n, n)).astype(np.float32)

    for _ in range(warmup):
        _ = a @ b

    times = []
    c = np.empty((n, n), dtype=np.float32)
    for _ in range(repeats):
        t0 = time.perf_counter()
        np.matmul(a, b, out=c)
        t1 = time.perf_counter()
        times.append(t1 - t0)

    med = statistics.median(times)
    gflops = (2.0 * n * n * n) / med * 1e-9
    return med * 1e3, gflops


def bench_gemv(n: int, warmup: int = 5, repeats: int = 30) -> tuple[float, float, float]:
    rng = np.random.default_rng(3)
    w = rng.uniform(-1.0, 1.0, size=(n, n)).astype(np.float32)
    x = rng.uniform(-1.0, 1.0, size=(n,)).astype(np.float32)

    for _ in range(warmup):
        _ = w @ x

    times = []
    y = np.empty((n,), dtype=np.float32)
    for _ in range(repeats):
        t0 = time.perf_counter()
        np.matmul(w, x, out=y)
        t1 = time.perf_counter()
        times.append(t1 - t0)

    med = statistics.median(times)
    gflops = (2.0 * n * n) / med * 1e-9
    gbps = ((n * n + 2 * n) * 4.0) / med * 1e-9
    return med * 1e3, gflops, gbps


def main() -> None:
    print("=== Numpy BLAS backend ===")
    try:
        cfg = np.sho_config(mode="dicts")
        blas = cfg.get("Build Dependencies", {}).get("Blas", {})
        print(f"BLAS: {blas.get('name', 'unknown')} {blas.get('version', '')}")
    except Exception:
        np.show_config()

    print("\n=== NumPy SGEMM (float32) ===")
    for n in [256, 512, 1000, 1024]:
        ms, gflops = bench_sgemm(n)
        print(f"NumPy_SGEMM/{n:<4d}  {ms:8.3f} ms   GFLOP/s={gflops:7.2f}")

    print("\n=== NumPy GEMV (float32) ===")
    for n in [4096]:
        ms, gflops, gbps = bench_gemv(n)
        print(f"NumPy_GEMV/{n:<4d}   {ms:8.3f} ms   GB/s={gbps:6.2f}   GFLOP/s={gflops:6.2f}")


if __name__ == "__main__":
    main()