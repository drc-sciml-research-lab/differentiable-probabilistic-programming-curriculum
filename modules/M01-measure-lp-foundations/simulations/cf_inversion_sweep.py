# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "jax>=0.4.30",
#   "numpy>=1.26",
#   "matplotlib>=3.8",
# ]
# ///
"""Standalone PEP 723 benchmark verifying M1 float64 CF inversion and tail-index bounds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dpp_core.measure_lp import (  # noqa: E402
    estimate_ccdf_tail_slope,
    estimate_hill_tail_exponent,
    fft_cf_invert_pdf,
    gil_pelaez_cdf,
    gil_pelaez_pdf,
)
from dpp_core.prng import make_key  # noqa: E402
from dpp_core.processes import sample_alpha_stable  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="M1 CF inversion and tail-index verification sweep.")
    parser.add_argument("--no-plot", action="store_true", help="Skip saving PNG output.")
    args = parser.parse_args()

    x = jnp.linspace(-8.0, 8.0, 321, dtype=jnp.float64)
    c_pdf_exact = 1.0 / (np.pi * (1.0 + x**2))
    c_cdf_exact = 0.5 + jnp.arctan(x) / np.pi
    g_pdf_exact = jnp.exp(-0.25 * x**2) / (2.0 * np.sqrt(np.pi))
    g_cdf_exact = 0.5 * (1.0 + jax.scipy.special.erf(x / 2.0))

    c_gp_pdf = float(jnp.max(jnp.abs(gil_pelaez_pdf(x, 1.0) - c_pdf_exact)))
    c_gp_cdf = float(jnp.max(jnp.abs(gil_pelaez_cdf(x, 1.0) - c_cdf_exact)))
    g_gp_pdf = float(jnp.max(jnp.abs(gil_pelaez_pdf(x, 2.0) - g_pdf_exact)))
    g_gp_cdf = float(jnp.max(jnp.abs(gil_pelaez_cdf(x, 2.0) - g_cdf_exact)))

    xg_c, fft_c = fft_cf_invert_pdf(1.0, n_grid=4096, dx=0.05)
    xg_g, fft_g = fft_cf_invert_pdf(2.0, n_grid=4096, dx=0.05)
    m_c = (np.asarray(xg_c) >= -8.0) & (np.asarray(xg_c) <= 8.0)
    c_fft = float(np.max(np.abs(np.asarray(fft_c)[m_c] - 1.0 / (np.pi * (1.0 + np.asarray(xg_c)[m_c] ** 2)))))
    g_fft = float(
        np.max(np.abs(np.asarray(fft_g)[m_c] - np.exp(-0.25 * np.asarray(xg_g)[m_c] ** 2) / (2.0 * np.sqrt(np.pi))))
    )

    print("=== M1 Float64 CF Inversion Accuracy ===")
    print(f"{'Distribution':<18} {'GP PDF err':>12} {'GP CDF err':>12} {'FFT PDF err':>12}")
    print(f"{'Cauchy (a=1)':<18} {c_gp_pdf:12.3e} {c_gp_cdf:12.3e} {c_fft:12.3e}")
    print(f"{'Gaussian N(0,2)':<18} {g_gp_pdf:12.3e} {g_gp_cdf:12.3e} {g_fft:12.3e}")

    print("\n=== M1 Tail Exponent Recovery (N=50000, upper tail) ===")
    print(f"{'True alpha':<12} {'CCDF slope':>12} {'Hill (2%)':>12}")
    for i, a in enumerate((0.9, 1.3, 1.7)):
        s = sample_alpha_stable(make_key(100 + i), (50000,), alpha=a, beta=0.0, scale=1.0)
        cc = float(estimate_ccdf_tail_slope(s, q_low=0.95, q_high=0.996)["alpha_hat"])
        hi = float(estimate_hill_tail_exponent(s, k_fraction=0.02))
        print(f"{a:<12.2f} {cc:12.3f} {hi:12.3f}")

    if not args.no_plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        ax.plot(np.asarray(x), np.asarray(c_pdf_exact), label="Cauchy(0,1)")
        ax.plot(np.asarray(x), np.asarray(g_pdf_exact), label="Gaussian N(0,2)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("m01_cf_inversion.png", dpi=150)
        plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
