# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "jax>=0.4.30",
#   "equinox>=0.11",
#   "numpy>=1.26",
# ]
# ///
"""Standalone PEP 723 benchmark for M2 IFT custom-VJP gradcheck and XLA recompilation count."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dpp_core.autodiff import (  # noqa: E402
    DampedFixedPointSolver,
    benchmark_unrolled_vs_ift,
    count_jit_compilations,
    solve_fixed_point_ift,
)
from dpp_core.prng import make_key  # noqa: E402
from dpp_core.testing import complex_step_grad  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="M2 IFT & XLA recompilation benchmark.")
    parser.add_argument("--no-plot", action="store_true")
    _ = parser.parse_args()

    solver = DampedFixedPointSolver(8, make_key(7), spectral_scale=0.55, damping=0.6, tol=1e-13)
    x = jnp.linspace(-0.4, 0.4, 8, dtype=jnp.float64)
    loss = lambda a0: 0.5 * jnp.sum(solve_fixed_point_ift(jnp.stack([a0, 0.2]), solver.w_mat, x, damping=0.6, tol=1e-13) ** 2)  # noqa: E731
    g_ift = float(jax.grad(loss)(jnp.asarray(0.7, dtype=jnp.float64)))
    g_cs = float(complex_step_grad(loss, 0.7, h=1e-20))
    print("=== M2 IFT Custom-VJP vs Complex-Step ===")
    print(f"  g_ift={g_ift:.12f}  g_cs={g_cs:.12f}  abs_err={abs(g_ift - g_cs):.3e}")

    c_same = count_jit_compilations(lambda z: jnp.sin(z) ** 2, [jnp.ones(16)] * 4)
    c_var = count_jit_compilations(lambda z: jnp.sin(z) ** 2, [jnp.ones(8), jnp.ones(16), jnp.ones(32), jnp.ones(64)])
    print(f"\n=== M2 XLA Recompilations ===\n  same_shape={c_same}  varied_shapes={c_var}")

    b = benchmark_unrolled_vs_ift(dim=16, n_iters=60, damping=0.7)
    print(f"\n=== M2 IFT vs Unrolled ===\n  max_grad_diff={b['max_grad_diff']:.3e}  ift_ms={b['ift_ms']:.3f}  unrolled_ms={b['unrolled_ms']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
