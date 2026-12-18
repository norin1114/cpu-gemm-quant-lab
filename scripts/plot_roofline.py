#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "matplotlib",
#     "numpy",
# ]
# ///
"""Generate Roofline and optimization-ladder charts from Google Benchmark JSON files."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def to_ms(value: float, unit: str) -> float:
    scale = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1e3}
    return value * scale.get(unit, 1.0)


def normalize_name(raw: str) -> str:
    name = raw
    for suffix in ("_median", "_mean", "_stddev", "_cv"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    if name.endswith("/real_time"):
        name = name[: -len("/real_time")]
    return name


def load_benchmarks(json_paths: list[Path]) -> dict[str, dict[str, float]]:
    """Load Google Benchmark JSONs, preferring aggregate median over single iterations."""
    records: dict[str, tuple[int, dict[str, float]]] = {}
    for path in sorted(json_paths):
        data = json.loads(path.read_text(encoding="utf-8"))
        for bm in data.get("benchmarks", []):
            run_type = bm.get("run_type", "iteration")
            agg = bm.get("aggregate_name", "")
            if run_type == "aggregate" and agg != "median":
                continue

            priority = 2 if (run_type == "aggregate" and agg == "median") else 1
            key = normalize_name(bm["name"])
            entry = {
                "ms": to_ms(float(bm.get("real_time", 0.0)), bm.get("time_unit", "ms")),
                "gflops": float(bm.get("GFLOP/s", 0.0)),
                "gbps": float(bm.get("GB/s", 0.0)),
            }

            prev = records.get(key)
            if prev is None or priority >= prev[0]:
                records[key] = (priority, entry)

    return {k: v[1] for k, v in records.items()}


def plot_roofline(
    bms: dict[str, dict[str, float]],
    peak_gflops: float,
    peak_bw: float,
    openblas_sgemm_1000: float | None,
    openblas_gemv_4096: float | None,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10.0, 6.0), dpi=180)

    # Roofline curve
    ai_grid = np.logspace(-1, 3, 400)
    roof = np.minimum(peak_gflops, peak_bw * ai_grid)
    ridge_ai = peak_gflops / peak_bw

    ax.loglog(ai_grid, roof, color="#1f2937", linewidth=2.4, zorder=3)
    ax.axvline(ridge_ai, color="#9ca3af", linestyle="--", linewidth=1.1, zorder=2)

    ax.set_xlim(0.12, 600)
    ax.set_ylim(0.6, peak_gflops * 1.8)
    ax.set_xlabel("Arithmetic Intensity (FLOP / Byte)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Measured Performance (GFLOP/s)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "Roofline Analysis: Compute-Bound SGEMM vs. Bandwidth-Bound Quantized GEMV",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(True, which="major", linestyle="-", alpha=0.25)
    ax.grid(True, which="minor", linestyle=":", alpha=0.15)

    # グリッドや破線と重なっても読みやすくするための薄い白背景
    label_bbox = dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.82)

    # Ridge Point は下の空きスペースへ移動（Q4_0 と衝突させない）
    ax.text(
        ridge_ai * 1.12,
        1.25,
        f"Ridge Point\n$I_{{ridge}}$ = {ridge_ai:.1f} FLOP/B",
        fontsize=8.5,
        color="#4b5563",
        va="bottom",
        ha="left",
        bbox=label_bbox,
        zorder=7,
    )

    # 理論ピーク上限ラベル
    ax.text(
        ridge_ai * 1.25,
        peak_gflops * 1.08,
        f"Theoretical AVX2+FMA Peak ({peak_gflops:.0f} GFLOP/s, 4T)",
        fontsize=8.5,
        color="#374151",
        va="bottom",
        ha="left",
    )

    # GEMV points (4096x4096)
    # (key, label, color, marker, xytext, ha, va, use_arrow)
    gemv_specs = [
        ("BM_GemvFp32/4096", "GEMV FP32 (Naive 1T)", "#94a3b8", "o", (10, 0), "left", "center", False),
        ("BM_GemvFp32Avx2Omp/4096", "GEMV FP32 (AVX2+OMP 4T)", "#2563eb", "o", (14, -20), "left", "top", True),
        ("BM_GemvQ8Avx2Omp/4096", "GEMV Q8_0 (AVX2+OMP 4T)", "#059669", "s", (4, -24), "left", "top", True),
        ("BM_GemvQ4Avx2Omp/4096", "GEMV Q4_0 (4T)", "#d97706", "D", (8, 16), "left", "bottom", True),
    ]
    gemv_pts: list[tuple[float, float]] = []
    for key, label, color, marker, offset, ha, va, use_arrow in gemv_specs:
        if key not in bms or bms[key]["gbps"] <= 0:
            continue
        ai = bms[key]["gflops"] / bms[key]["gbps"]
        perf = bms[key]["gflops"]
        ax.scatter(
            ai, perf, s=75, color=color, marker=marker, zorder=5, edgecolors="white", linewidth=0.8
        )
        arrow = dict(arrowstyle="-", color=color, lw=0.8, alpha=0.65) if use_arrow else None
        ax.annotate(
            f"{label}\n({perf:.1f} GFLOP/s)",
            xy=(ai, perf),
            xytext=offset,
            textcoords="offset points",
            fontsize=8,
            color=color,
            fontweight="bold",
            ha=ha,
            va=va,
            bbox=label_bbox,
            arrowprops=arrow,
            zorder=7,
        )
        if "Omp" in key:
            gemv_pts.append((ai, perf))

    # 量子化で算術強度が右へ移動する矢印
    if len(gemv_pts) >= 2:
        for (x0, y0), (x1, y1) in zip(gemv_pts, gemv_pts[1:]):
            ax.annotate(
                "",
                xy=(x1, y1),
                xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", color="#6b7280", lw=1.2, ls=":", shrinkA=6, shrinkB=6),
                zorder=4,
            )

    # SGEMM points (N=1000, AI = N/6 = 166.7) -> 全ラベルを ha="right" でマーカーの左へ逃がす
    sgemm_ai = 1000.0 / 6.0
    sgemm_specs = [
        ("BM_SgemmIkj/1000", "SGEMM i-k-j (1T)", "#94a3b8", "^", (-14, 0), "center", False),
        ("BM_SgemmAvx2Omp/1000", "SGEMM 4x8 AVX2+OMP (4T)", "#7c3aed", "^", (-18, -16), "top", True),
        ("BM_SgemmPackedAvx2Omp/1000", "SGEMM Packed 6x16 (4T)", "#dc2626", "*", (-18, -2), "center", True),
    ]
    for key, label, color, marker, offset, va, use_arrow in sgemm_specs:
        if key not in bms:
            continue
        perf = bms[key]["gflops"]
        size = 160 if marker == "*" else 80
        ax.scatter(
            sgemm_ai, perf, s=size, color=color, marker=marker, zorder=6, edgecolors="white", linewidth=0.7
        )
        arrow = dict(arrowstyle="-", color=color, lw=0.8, alpha=0.65) if use_arrow else None
        ax.annotate(
            f"{label} ({perf:.1f})",
            xy=(sgemm_ai, perf),
            xytext=offset,
            textcoords="offset points",
            fontsize=8,
            color=color,
            fontweight="bold",
            ha="right",
            va=va,
            bbox=label_bbox,
            arrowprops=arrow,
            zorder=7,
        )

    # Optional OpenBLAS reference markers
    if openblas_gemv_4096 is not None:
        ax.scatter(0.5, openblas_gemv_4096, s=60, color="#111827", marker="x", zorder=6)
        ax.annotate(
            f"OpenBLAS GEMV 4T\n({openblas_gemv_4096:.1f} GFLOP/s)",
            xy=(0.5, openblas_gemv_4096),
            xytext=(-18, 28),
            textcoords="offset points",
            fontsize=7.8,
            color="#111827",
            ha="center",
            va="bottom",
            bbox=label_bbox,
            arrowprops=dict(arrowstyle="-", color="#4b5563", lw=0.8, alpha=0.7),
            zorder=7,
        )
    if openblas_sgemm_1000 is not None:
        ax.scatter(sgemm_ai, openblas_sgemm_1000, s=65, color="#111827", marker="x", zorder=6)
        ax.annotate(
            f"OpenBLAS SGEMM 4T ({openblas_sgemm_1000:.1f})",
            xy=(sgemm_ai, openblas_sgemm_1000),
            xytext=(-18, 20),
            textcoords="offset points",
            fontsize=7.8,
            color="#111827",
            ha="right",
            va="bottom",
            bbox=label_bbox,
            arrowprops=dict(arrowstyle="-", color="#4b5563", lw=0.8, alpha=0.7),
            zorder=7,
        )

    fig.tight_layout()

    # tight_layout 後の実描画座標から斜め線の正確な傾きを計算し、左上の空き領域へ配置
    p1 = ax.transData.transform((1.0, peak_bw))
    p2 = ax.transData.transform((2.0, peak_bw * 2.0))
    slope_angle = float(np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0])))
    bw_x = max(1.35, ridge_ai * 0.14)
    ax.text(
        bw_x,
        peak_bw * bw_x * 1.24,
        f"DRAM Bandwidth Ceiling ({peak_bw:.1f} GB/s)",
        fontsize=8.5,
        color="#374151",
        rotation=slope_angle,
        rotation_mode="anchor",
        ha="left",
        va="bottom",
    )

    fig.savefig(out_path)
    plt.close(fig)


def plot_ladder(
    bms: dict[str, dict[str, float]],
    openblas_sgemm_1000: float | None,
    openblas_gemv_4096: float | None,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=180)

    # --- Panel 1: SGEMM Optimization Ladder (N=1000 vs N=1024) ---
    sgemm_stages = [
        ("i-k-j\n(1T)", "BM_SgemmIkj"),
        ("Tiled 64x64\n(1T)", "BM_SgemmTiled"),
        ("4x8 AVX2+OMP\n(4T)", "BM_SgemmAvx2Omp"),
        ("Packed 6x16\n(4T)", "BM_SgemmPackedAvx2Omp"),
    ]
    labels = [s[0] for s in sgemm_stages]
    v1000 = [bms.get(f"{s[1]}/1000", {}).get("gflops", 0.0) for s in sgemm_stages]
    v1024 = [bms.get(f"{s[1]}/1024", {}).get("gflops", 0.0) for s in sgemm_stages]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, v1000, width=w, label="N = 1000 (no 4KiB conflict)", color="#2563eb")
    b2 = ax1.bar(x + w / 2, v1024, width=w, label="N = 1024 (4KiB stride)", color="#dc2626")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}", ha="center", va="bottom", fontsize=8)

    if openblas_sgemm_1000 is not None:
        ax1.axhline(openblas_sgemm_1000, color="#111827", linestyle="--", linewidth=1.2, label=f"OpenBLAS 4T ({openblas_sgemm_1000:.1f})")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Throughput (GFLOP/s)", fontsize=10, fontweight="bold")
    ax1.set_title("SGEMM Optimization Ladder (4-Core)", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, max(max(v1000 + v1024), openblas_sgemm_1000 or 0.0) * 1.22)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.legend(fontsize=8, loc="upper left")

    # --- Panel 2: GEMV (4096x4096) FP32 vs Quantized ---
    gemv_stages = [
        ("FP32\nNaive 1T", "BM_GemvFp32/4096", "#94a3b8"),
        ("FP32\nAVX2 1T", "BM_GemvFp32Avx2/4096", "#60a5fa"),
        ("FP32\nAVX2 4T", "BM_GemvFp32Avx2Omp/4096", "#2563eb"),
        ("Q8_0\nAVX2 4T", "BM_GemvQ8Avx2Omp/4096", "#059669"),
        ("Q4_0\nAVX2 4T", "BM_GemvQ4Avx2Omp/4096", "#d97706"),
    ]
    g_labels = [s[0] for s in gemv_stages]
    g_vals = [bms.get(s[1], {}).get("gflops", 0.0) for s in gemv_stages]
    g_ms = [bms.get(s[1], {}).get("ms", 0.0) for s in gemv_stages]
    g_colors = [s[2] for s in gemv_stages]

    xg = np.arange(len(g_labels))
    bars = ax2.bar(xg, g_vals, width=0.55, color=g_colors)
    for bar, ms in zip(bars, g_ms):
        h = bar.get_height()
        if h > 0:
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.7,
                f"{h:.1f}\n({ms:.2f}ms)",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    if openblas_gemv_4096 is not None:
        ax2.axhline(openblas_gemv_4096, color="#111827", linestyle="--", linewidth=1.2, label=f"OpenBLAS FP32 4T ({openblas_gemv_4096:.1f})")
        ax2.legend(fontsize=8, loc="upper left")

    ax2.set_xticks(xg)
    ax2.set_xticklabels(g_labels, fontsize=8.5)
    ax2.set_ylabel("Effective Throughput (GFLOP/s)", fontsize=10, fontweight="bold")
    ax2.set_title("GEMV (4096×4096): Breaking FP32 Bandwidth Wall", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, max(g_vals + [openblas_gemv_4096 or 0.0]) * 1.25)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Roofline and optimization ladder from benchmark JSONs.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs"))
    parser.add_argument("--cores", type=int, default=4, help="Physical core count for peak FLOP/s")
    parser.add_argument("--ghz", type=float, default=2.5, help="Sustained all-core AVX2 clock (GHz)")
    parser.add_argument("--peak-gflops", type=float, default=None, help="Override theoretical peak GFLOP/s")
    parser.add_argument("--peak-bw", type=float, default=None, help="Override empirical DRAM bandwidth (GB/s)")
    parser.add_argument("--openblas-sgemm", type=float, default=None, help="Optional OpenBLAS SGEMM N=1000 GFLOP/s")
    parser.add_argument("--openblas-gemv", type=float, default=None, help="Optional OpenBLAS GEMV N=4096 GFLOP/s")
    args = parser.parse_args()

    json_paths = sorted(args.results_dir.glob("*.json"))
    if not json_paths:
        raise SystemExit(f"No JSON files found in {args.results_dir}")

    bms = load_benchmarks(json_paths)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Estimate DRAM bandwidth ceiling from STREAM Triad OMP (x4/3 RFO) and FP32 GEMV OMP
    triad_rfo = bms.get("BM_StreamTriadOmp", {}).get("gbps", 0.0) * (4.0 / 3.0)
    gemv_fp32_bw = bms.get("BM_GemvFp32Avx2Omp/4096", {}).get("gbps", 0.0)
    peak_bw = args.peak_bw if args.peak_bw is not None else max(triad_rfo, gemv_fp32_bw, 21.0)
    peak_gflops = args.peak_gflops if args.peak_gflops is not None else (args.cores * 32.0 * args.ghz)

    print(f"Loaded {len(bms)} benchmark entries from {[p.name for p in json_paths]}")
    print(f"Roofline parameters: P_peak={peak_gflops:.1f} GFLOP/s, B_peak={peak_bw:.2f} GB/s, I_ridge={peak_gflops/peak_bw:.1f} FLOP/B")

    plot_roofline(bms, peak_gflops, peak_bw, args.openblas_sgemm, args.openblas_gemv, args.out_dir / "roofline.png")
    plot_ladder(bms, args.openblas_sgemm, args.openblas_gemv, args.out_dir / "optimization_ladder.png")
    print(f"Saved: {args.out_dir / 'roofline.png'} and {args.out_dir / 'optimization_ladder.png'}")


if __name__ == "__main__":
    main()