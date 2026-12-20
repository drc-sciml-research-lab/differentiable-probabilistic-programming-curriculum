# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "jax>=0.4.30",
#   "numpy>=1.26",
# ]
# ///
"""Standalone PEP 723 benchmark for M5 CMS ECF GoF, fBm covariance, and FLOM stability."""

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

from dpp_core.prng import make_key, split_keys  # noqa: E402
from dpp_core.processes import (  # noqa: E402
    ecf_stable_gof,
    fgn_autocovariance,
    flom_dispersion_curve,
    sample_alpha_stable,
    sample_fgn_davies_harte,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="M5 stochastic processes benchmark.")
    parser.add_argument("--no-plot", action="store_true")
    _ = parser.parse_args()

    print("=== M5 Nolan S^0 CMS ECF Goodness-of-Fit (N=20000) ===")
    for i, (a, b) in enumerate(((0.8, 0.5), (1.0, 0.6), (1.5, -0.4), (2.0, 0.0))):
        s = sample_alpha_stable(make_key(10 + i), (20000,), alpha=a, beta=b, scale=1.0)
        res = ecf_stable_gof(s, alpha=a, beta=b, scale=1.0)
        print(f"  alpha={a:.1f} beta={b:+.1f}  max_diff={float(res['max_abs_diff']):.4f}  rmse={float(res['rmse']):.4f}")

    print("\n=== M5 Davies-Harte fGn Covariance Error (H=0.75, 2000 paths) ===")
    paths = jax.vmap(lambda k: sample_fgn_davies_harte(k, 128, 0.75))(split_keys(make_key(99), 2000))
    emp = np.array([float(jnp.mean(paths[:, : 128 - k] * paths[:, k:])) for k in range(8)])
    theo = np.asarray(fgn_autocovariance(jnp.arange(8), 0.75))
    print(f"  max|emp - theo| = {float(np.max(np.abs(emp - theo))):.4f}")

    print("\n=== M5 FLOM Growth Ratio (N=16384 / N=256) at alpha=1.2 ===")
    x = sample_alpha_stable(make_key(42), (16384,), alpha=1.2, beta=0.0, scale=1.0)
    flom = np.asarray(flom_dispersion_curve(x, jnp.asarray([0.6, 2.0], dtype=jnp.float64)))
    print(f"  p=0.6 (<alpha): ratio={flom[0, -1] / flom[0, 0]:.2f}  p=2.0 (>alpha): ratio={flom[1, -1] / flom[1, 0]:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
