# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "jax>=0.4.30",
#   "numpy>=1.26",
# ]
# ///
"""Standalone PEP 723 benchmark for M7 fractional operators and Stynes graded Caputo L1."""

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

from dpp_core.fractional import (  # noqa: E402
    gl_fractional_deriv_direct,
    gl_fractional_deriv_fft,
    measure_caputo_l1_orders,
    mittag_leffler,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="M7 fractional calculus benchmark.")
    parser.add_argument("--no-plot", action="store_true")
    _ = parser.parse_args()

    z = jnp.linspace(-2.0, 2.0, 9, dtype=jnp.float64)
    err_exp = float(jnp.max(jnp.abs(mittag_leffler(z, 1.0, 1.0) - jnp.exp(z))))
    z_pos = jnp.linspace(0.0, 2.0, 9, dtype=jnp.float64)
    err_cosh = float(jnp.max(jnp.abs(mittag_leffler(z_pos, 2.0, 1.0) - jnp.cosh(jnp.sqrt(z_pos)))))
    print(f"=== M7 Mittag-Leffler Exact Recovery ===\n  E_{{1,1}} vs exp max_err={err_exp:.3e}\n  E_{{2,1}} vs cosh max_err={err_cosh:.3e}")

    t = jnp.linspace(0.0, 1.0, 128, dtype=jnp.float64)
    dt = float(t[1] - t[0])
    y = jnp.sin(2.0 * np.pi * t) + 0.5 * t**2
    beta = 0.65
    d_dir = gl_fractional_deriv_direct(y, beta, dt)
    d_fft = gl_fractional_deriv_fft(y, beta, dt)
    fft_err = float(jnp.max(jnp.abs(d_fft - d_dir)))

    loss = lambda yy, bb: jnp.sum(jnp.sin(gl_fractional_deriv_fft(yy, bb, dt)))  # noqa: E731
    g_y, g_b = jax.grad(loss, argnums=(0, 1))(y, beta)
    eps = 1e-6
    fd_b = float((loss(y, beta + eps) - loss(y, beta - eps)) / (2.0 * eps))
    print(
        f"\n=== M7 GL Toeplitz-FFT & Custom VJP (N=128, beta={beta}) ===\n"
        f"  max |FFT - direct|={fft_err:.3e}\n"
        f"  dL/dbeta: vjp={float(g_b):.10f}  fd={fd_b:.10f}  abs_err={abs(float(g_b) - fd_b):.3e}\n"
        f"  ||dL/dy||_2={float(jnp.linalg.norm(g_y)):.6f}"
    )

    ord_res = measure_caputo_l1_orders(beta=0.5, lam=1.0, ns=(32, 64, 128, 256))
    print(
        f"\n=== M7 Stynes Graded Caputo L1 Orders (beta=0.5, r_opt={ord_res['r_opt']:.1f}) ===\n"
        f"  uniform slope={ord_res['order_uniform']:.3f} (theory 0.500)\n"
        f"  graded  slope={ord_res['order_graded']:.3f} (theory 1.500)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
