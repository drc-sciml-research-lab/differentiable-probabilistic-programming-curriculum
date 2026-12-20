# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy>=1.26",
#     "matplotlib>=3.9",
# ]
# ///
"""Standalone pure-NumPy numerical calibration traps script for M0.

Usage:
    uv run --frozen python modules/M00-entry-diagnostic/simulations/calibration_traps.py --no-plot
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def finite_diff_table() -> list[tuple[float, float, float, float]]:
    x0 = 1.5
    exact = float(np.exp(x0) * (np.sin(x0) + np.cos(x0)))

    def _f(x):
        return np.exp(x) * np.sin(x)

    rows = []
    for h in (1e-1, 1e-3, 1e-5, 1e-7, 1e-9, 1e-12):
        e32 = abs(float((_f(np.float32(x0 + h)) - _f(np.float32(x0))) / np.float32(h)) - exact)
        e64 = abs(float((_f(x0 + h) - _f(x0)) / h) - exact)
        ecs = abs(float(np.imag(_f(x0 + 1j * h)) / h) - exact)
        rows.append((h, e32, e64, ecs))
    return rows


def vandermonde_conditioning_table() -> list[tuple[int, float, float, float]]:
    t = np.linspace(0.0, 1.0, 40, dtype=np.float64)
    rows = []
    for deg in (4, 8, 10, 12):
        a = np.vander(t, N=deg + 1, increasing=True)
        x_true = np.ones(deg + 1, dtype=np.float64)
        b = a @ x_true
        cond_a = float(np.linalg.cond(a))
        x_norm = np.linalg.solve(a.T @ a, a.T @ b)
        x_svd, *_ = np.linalg.lstsq(a, b, rcond=None)
        err_norm = float(np.linalg.norm(x_norm - x_true) / np.linalg.norm(x_true))
        err_svd = float(np.linalg.norm(x_svd - x_true) / np.linalg.norm(x_true))
        rows.append((deg, cond_a, err_norm, err_svd))
    return rows


def cauchy_lln_table(seed: int = 42, reps: int = 400) -> list[tuple[int, float, float]]:
    rng = np.random.default_rng(seed)
    rows = []
    for n in (100, 1_000, 10_000, 50_000):
        g_means = np.mean(rng.standard_normal((reps, n)), axis=1)
        c_means = np.mean(rng.standard_cauchy((reps, n)), axis=1)
        g_iqr = float(np.percentile(g_means, 75) - np.percentile(g_means, 25))
        c_iqr = float(np.percentile(c_means, 75) - np.percentile(c_means, 25))
        rows.append((n, g_iqr, c_iqr))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M0 numerical & statistical calibration traps.")
    parser.add_argument("--no-plot", action="store_true", help="Skip saving matplotlib figure.")
    parser.add_argument("--out", type=Path, default=Path("m00_calibration_traps.png"))
    args = parser.parse_args(argv)

    fd_rows = finite_diff_table()
    print("=== Trap 1: Finite-Difference Cancellation V-Curve (f(x) = exp(x) sin(x) at x=1.5) ===")
    print(f"  {'h':>9s} | {'err(f32)':>10s} | {'err(f64)':>10s} | {'err(cstep)':>10s}")
    for h, e32, e64, ecs in fd_rows:
        print(f"  {h:9.1e} | {e32:10.2e} | {e64:10.2e} | {ecs:10.2e}")

    v_rows = vandermonde_conditioning_table()
    print("\n=== Trap 2: Normal Equations (A^T A) vs. SVD/QR on Vandermonde System ===")
    print(f"  {'deg':>3s} | {'kappa(A)':>10s} | {'err(normeq)':>11s} | {'err(SVD)':>10s}")
    for deg, cond_a, err_norm, err_svd in v_rows:
        print(f"  {deg:3d} | {cond_a:10.2e} | {err_norm:11.2e} | {err_svd:10.2e}")

    c_rows = cauchy_lln_table()
    print("\n=== Trap 3: Cauchy vs. Gaussian Sample-Mean Spread (IQR across 400 reps) ===")
    print(f"  {'N':>7s} | {'Gauss IQR':>10s} | {'Cauchy IQR':>10s}")
    for n, g_iqr, c_iqr in c_rows:
        print(f"  {n:7d} | {g_iqr:10.4f} | {c_iqr:10.4f}")

    print("\nTakeaways:")
    print("  1. float32 finite differences stall near ~1e-4; complex step hits ~1e-15 (ADR-0003).")
    print("  2. Normal equations square kappa(A) and lose all float64 digits past kappa ~ 1e8; use QR/SVD.")
    print("  3. Cauchy sample mean IQR stays ~2.0 at every N (LLN fails when E[|X|] = infinity).")

    if not args.no_plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
        hs = [r[0] for r in fd_rows]
        axes[0].loglog(hs, [max(r[1], 1e-17) for r in fd_rows], "o-", label="f32 forward diff")
        axes[0].loglog(hs, [max(r[2], 1e-17) for r in fd_rows], "s-", label="f64 forward diff")
        axes[0].loglog(hs, [max(r[3], 1e-17) for r in fd_rows], "^--", label="complex step")
        axes[0].set_xlabel("Step h")
        axes[0].set_ylabel("Absolute error")
        axes[0].set_title("Cancellation V-Curve")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.3, which="both")

        degs = [r[0] for r in v_rows]
        axes[1].semilogy(degs, [max(r[2], 1e-17) for r in v_rows], "o-", label="Normal eq (A^T A)")
        axes[1].semilogy(degs, [max(r[3], 1e-17) for r in v_rows], "s-", label="SVD (lstsq)")
        axes[1].set_xlabel("Vandermonde degree")
        axes[1].set_ylabel("Relative solution error")
        axes[1].set_title("Condition-Number Squaring")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.3, which="both")

        fig.tight_layout()
        fig.savefig(args.out, dpi=150)
        print(f"\nSaved figure -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
