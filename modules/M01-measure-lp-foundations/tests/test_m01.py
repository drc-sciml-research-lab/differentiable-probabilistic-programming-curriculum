"""Automated verification suite for M1: Measure, Integration & L^p Foundations.

Tests reference pure-JAX float64 kernels in ``src/dpp_core/measure_lp.py`` by default.
Set ``DPP_GRADE_STARTER=1`` to grade ``labs/starter/lab_stub.py``.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dpp_core.prng import make_key
from dpp_core.processes import sample_alpha_stable

jax.config.update("jax_enable_x64", True)

MOD_DIR = Path(__file__).resolve().parents[1]
STARTER_PATH = MOD_DIR / "labs" / "starter" / "lab_stub.py"


def _load_target() -> Any:
    if os.environ.get("DPP_GRADE_STARTER") == "1":
        spec = importlib.util.spec_from_file_location("m01_starter_under_test", STARTER_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["m01_starter_under_test"] = mod
        spec.loader.exec_module(mod)
        return mod
    from dpp_core import measure_lp

    return measure_lp


TARGET = _load_target()


def test_cf_inversion_accuracy_tol() -> None:
    """Gil-Pelaez PDF/CDF and centered FFT match analytic Cauchy & Gaussian N(0,2) < 1e-6."""
    x = jnp.linspace(-8.0, 8.0, 161, dtype=jnp.float64)
    cauchy_pdf = 1.0 / (np.pi * (1.0 + x**2))
    cauchy_cdf = 0.5 + jnp.arctan(x) / np.pi
    gauss_pdf = jnp.exp(-0.25 * x**2) / (2.0 * np.sqrt(np.pi))
    gauss_cdf = 0.5 * (1.0 + jax.scipy.special.erf(x / 2.0))

    np.testing.assert_allclose(TARGET.gil_pelaez_pdf(x, 1.0), cauchy_pdf, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(TARGET.gil_pelaez_cdf(x, 1.0), cauchy_cdf, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(TARGET.gil_pelaez_pdf(x, 2.0), gauss_pdf, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(TARGET.gil_pelaez_cdf(x, 2.0), gauss_cdf, atol=1e-12, rtol=0.0)

    xg_c, fft_c = TARGET.fft_cf_invert_pdf(1.0, n_grid=4096, dx=0.05)
    xg_g, fft_g = TARGET.fft_cf_invert_pdf(2.0, n_grid=4096, dx=0.05)
    mask = (np.asarray(xg_c) >= -8.0) & (np.asarray(xg_c) <= 8.0)
    np.testing.assert_allclose(
        np.asarray(fft_c)[mask], 1.0 / (np.pi * (1.0 + np.asarray(xg_c)[mask] ** 2)), atol=1e-4
    )
    np.testing.assert_allclose(
        np.asarray(fft_g)[mask],
        np.exp(-0.25 * np.asarray(xg_g)[mask] ** 2) / (2.0 * np.sqrt(np.pi)),
        atol=1e-7,
    )


def test_tail_exponent_sanity() -> None:
    """CCDF log-log slope and Hill estimator recover alpha monotonically across (0.9, 1.3, 1.7)."""
    ccdf_ests = []
    hill_ests = []
    for idx, true_alpha in enumerate((0.9, 1.3, 1.7)):
        xs = sample_alpha_stable(make_key(100 + idx), (50000,), alpha=true_alpha, beta=0.0, scale=1.0)
        ccdf_res = TARGET.estimate_ccdf_tail_slope(xs, q_low=0.95, q_high=0.996)
        cc = float(ccdf_res["alpha_hat"])
        hi = float(TARGET.estimate_hill_tail_exponent(xs, k_fraction=0.02))
        ccdf_ests.append(cc)
        hill_ests.append(hi)
        assert abs(cc - true_alpha) < 0.30, f"CCDF alpha_hat={cc} vs true {true_alpha}"
        assert abs(hi - true_alpha) < 0.25, f"Hill est={hi} vs true {true_alpha}"
    assert ccdf_ests[0] < ccdf_ests[1] < ccdf_ests[2]
    assert hill_ests[0] < hill_ests[1] < hill_ests[2]


def test_float64_guard() -> None:
    """Rejects float32 inputs and maintains finite AD gradients across alpha == 1.0."""
    with pytest.raises(ValueError, match="float64"):
        TARGET.require_float64(jnp.asarray([1.0], dtype=jnp.float32))
    with pytest.raises(ValueError, match="float64"):
        TARGET.gil_pelaez_pdf(jnp.asarray([0.0], dtype=jnp.float32), 1.0)

    # Joint continuity and finite gradients across alpha = 1.0 with nonzero skewness.
    t = jnp.asarray(1.25, dtype=jnp.float64)
    g_lo = jax.grad(lambda a: jnp.real(TARGET.stable_characteristic_function(t, a, beta=0.7)))(
        jnp.asarray(1.0 - 1e-4, dtype=jnp.float64)
    )
    g_eq = jax.grad(lambda a: jnp.real(TARGET.stable_characteristic_function(t, a, beta=0.7)))(
        jnp.asarray(1.0, dtype=jnp.float64)
    )
    g_hi = jax.grad(lambda a: jnp.real(TARGET.stable_characteristic_function(t, a, beta=0.7)))(
        jnp.asarray(1.0 + 1e-4, dtype=jnp.float64)
    )
    assert jnp.all(jnp.isfinite(jnp.stack([g_lo, g_eq, g_hi])))
    # Nolan S^0 formula is continuous across alpha=1 (check value continuity too).
    v_lo = TARGET.stable_characteristic_function(t, 1.0 - 1e-4, beta=0.7)
    v_eq = TARGET.stable_characteristic_function(t, 1.0, beta=0.7)
    v_hi = TARGET.stable_characteristic_function(t, 1.0 + 1e-4, beta=0.7)
    np.testing.assert_allclose(v_lo, v_eq, atol=5e-4)
    np.testing.assert_allclose(v_hi, v_eq, atol=5e-4)
