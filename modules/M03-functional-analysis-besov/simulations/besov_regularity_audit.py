# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "jax>=0.4.30",
#   "numpy>=1.26",
# ]
# ///
"""Standalone PEP 723 audit for M3 Parseval energy, Weierstrass slopes, and sparse jump Besov norms."""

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

from dpp_core.regularity import (  # noqa: E402
    besov_wavelet_norm,
    dwt_periodic_decompose,
    estimate_besov_regularity_exponent,
    weierstrass_signal,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="M3 Besov & Parseval audit.")
    parser.add_argument("--no-plot", action="store_true")
    _ = parser.parse_args()

    n = 2048
    t = jnp.arange(n, dtype=jnp.float64) / float(n)
    jump = jnp.where((t >= 0.25) & (t < 0.75), 1.0, 0.0)
    e_in = float(jnp.sum(jump * jump))
    print("=== M3 Parseval Energy Sanity ===")
    for wav in ("haar", "db3"):
        c, ds = dwt_periodic_decompose(jump, wavelet=wav, max_level=6)
        e_out = float(jnp.sum(c * c) + sum(jnp.sum(d * d) for d in ds))
        print(f"  {wav:<5} rel_err = {abs(e_out - e_in) / e_in:.3e}")

    print("\n=== M3 Weierstrass Slope s*(p) vs gamma ===")
    for g in (0.3, 0.5, 0.75):
        w = weierstrass_signal(n, g, n_terms=18)
        s2 = float(estimate_besov_regularity_exponent(w, 2.0, wavelet="db3", min_level=2, max_level=6))
        s06 = float(estimate_besov_regularity_exponent(w, 0.6, wavelet="db3", min_level=2, max_level=6))
        print(f"  gamma={g:.2f}  s*(2.0)={s2:.3f}  s*(0.6)={s06:.3f}")

    print("\n=== M3 Sparse Jump Regularity s*(p) vs 1/p ===")
    for p in (0.5, 1.0, 2.0):
        sp = float(estimate_besov_regularity_exponent(jump, p, wavelet="db3", min_level=1, max_level=6))
        bn = float(besov_wavelet_norm(jump, s=0.9 / p, p=p, q=None, wavelet="db3", max_level=6))
        print(f"  p={p:.1f}  s*(p)={sp:.3f} (theory {1.0/p:.3f})  B^{0.9/p:.2f}_{{{p:.1f},inf}}={bn:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
