"""Automated verification suite for M3: Functional Analysis, Operators & Regularity Spaces."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from dpp_core.regularity import quasi_triangle_constant, weierstrass_signal

jax.config.update("jax_enable_x64", True)

MOD_DIR = Path(__file__).resolve().parents[1]
STARTER_PATH = MOD_DIR / "labs" / "starter" / "lab_stub.py"


def _load_target() -> Any:
    if os.environ.get("DPP_GRADE_STARTER") == "1":
        spec = importlib.util.spec_from_file_location("m03_starter_under_test", STARTER_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["m03_starter_under_test"] = mod
        spec.loader.exec_module(mod)
        return mod
    from dpp_core import regularity

    return regularity


TARGET = _load_target()


def test_parseval_l2_sanity() -> None:
    """Both Haar and db3 periodized DWTs conserve Parseval energy to < 1e-12 in float64."""
    rng = np.random.default_rng(7)
    x = jnp.asarray(rng.standard_normal(1024), dtype=jnp.float64)
    e_in = float(jnp.sum(x * x))
    for wav in ("haar", "db3"):
        c_j, details = TARGET.dwt_periodic_decompose(x, wavelet=wav, max_level=5)
        e_out = float(jnp.sum(c_j * c_j) + sum(jnp.sum(d * d) for d in details))
        np.testing.assert_allclose(e_out, e_in, rtol=1e-12, atol=1e-12)


def test_weierstrass_regularity_slope() -> None:
    """Besov wavelet slope recovers Weierstrass Hölder exponent gamma across Banach and quasi-Banach p."""
    for gamma in (0.35, 0.55, 0.75):
        w = weierstrass_signal(2048, gamma, n_terms=18)
        for p in (0.6, 2.0):
            s_hat = float(TARGET.estimate_besov_regularity_exponent(w, p, wavelet="db3", min_level=2, max_level=6))
            assert abs(s_hat - gamma) < 0.08, f"Weierstrass gamma={gamma}, p={p}: got s_hat={s_hat}"

    # Verify finite AD gradient through smooth quasi-Banach norm at p=0.6.
    w0 = weierstrass_signal(256, 0.5, n_terms=10)
    g = jax.grad(lambda z: TARGET.besov_wavelet_norm(z, s=0.3, p=0.6, q=2.0, wavelet="db3", max_level=4))(w0)
    assert jnp.all(jnp.isfinite(g))


def test_piecewise_smooth_norm_bound() -> None:
    """Boxcar jump obeys s*(p) ~ 1/p, stays bounded in B^{0.9/p}_{p,inf}, and separates smooth Gagliardo order."""
    n = 2048
    t = jnp.arange(n, dtype=jnp.float64) / float(n)
    jump = jnp.where((t >= 0.25) & (t < 0.75), 1.0, 0.0)
    for p in (0.5, 1.0, 2.0):
        s_hat = float(TARGET.estimate_besov_regularity_exponent(jump, p, wavelet="db3", min_level=1, max_level=6))
        assert abs(s_hat - 1.0 / p) < 0.18, f"Jump p={p}: got s_hat={s_hat}, expected {1.0/p}"
        b_ok = float(TARGET.besov_wavelet_norm(jump, s=0.9 / p, p=p, q=None, wavelet="db3", max_level=6))
        assert np.isfinite(b_ok) and b_ok > 0.0

    # Quasi-triangle constant check
    np.testing.assert_allclose(float(quasi_triangle_constant(0.5)), 2.0, atol=1e-12)
    np.testing.assert_allclose(float(quasi_triangle_constant(2.0)), 1.0, atol=1e-12)

    # Gagliardo seminorm on jump: smaller at s=0.2 < 0.5 than at s=0.8 > 0.5
    gag_lo = float(TARGET.gagliardo_seminorm(jump, s=0.2, p=2.0, max_lag=64))
    gag_hi = float(TARGET.gagliardo_seminorm(jump, s=0.8, p=2.0, max_lag=64))
    assert np.isfinite(gag_lo) and gag_hi > 3.0 * gag_lo
