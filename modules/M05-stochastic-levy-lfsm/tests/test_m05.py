"""Automated verification suite for M5: Stochastic Processes, Levy/alpha-Stable Laws & LFSM."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from dpp_core.prng import make_key, split_keys
from dpp_core.processes import fgn_autocovariance, sample_alpha_stable, sample_lfsm_fft

jax.config.update("jax_enable_x64", True)

MOD_DIR = Path(__file__).resolve().parents[1]
STARTER_PATH = MOD_DIR / "labs" / "starter" / "lab_stub.py"


def _load_target() -> Any:
    if os.environ.get("DPP_GRADE_STARTER") == "1":
        spec = importlib.util.spec_from_file_location("m05_starter_under_test", STARTER_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["m05_starter_under_test"] = mod
        spec.loader.exec_module(mod)
        return mod
    from dpp_core import processes

    return processes


TARGET = _load_target()


def test_cms_ks_or_ecf_gof() -> None:
    """Nolan S^0 CMS sampler passes ECF GoF across alpha in {0.8, 1.0, 1.5, 2.0} including skewed beta."""
    for idx, (alpha, beta) in enumerate(((0.8, 0.5), (1.0, 0.6), (1.5, -0.4), (2.0, 0.0))):
        samples = sample_alpha_stable(make_key(10 + idx), (25000,), alpha=alpha, beta=beta, scale=1.0)
        res = TARGET.ecf_stable_gof(samples, alpha=alpha, beta=beta, scale=1.0, tol=0.04)
        assert bool(res["passed"]), f"ECF GoF failed at ({alpha}, {beta}): max_diff={float(res['max_abs_diff'])}"


def test_fbm_covariance_exactness() -> None:
    """Anchored Davies-Harte fBm matches exact covariance 0.5*(s^2H + t^2H - |s-t|^2H) and Gaussian codifference."""
    hurst = 0.75
    n = 64
    paths = jax.vmap(lambda k: TARGET.sample_fbm_davies_harte(k, n, hurst))(split_keys(make_key(123), 3000))
    paths_np = np.asarray(paths)
    assert np.allclose(paths_np[:, 0], 0.0, atol=1e-12)
    for s, t in ((10, 10), (20, 40), (35, 60)):
        expected = 0.5 * (s ** (2 * hurst) + t ** (2 * hurst) - abs(t - s) ** (2 * hurst))
        emp = float(np.mean(paths_np[:, s] * paths_np[:, t]))
        assert abs(emp - expected) / expected < 0.08, f"fBm Cov({s},{t}): {emp} vs {expected}"

    # Verify codifference matches theta^2 * Cov on Gaussian fGn increments.
    gauss_long = jnp.diff(TARGET.sample_fbm_davies_harte(make_key(555), 8193, 0.75))
    theta = 0.8
    cod = np.asarray(TARGET.empirical_codifference(gauss_long, max_lag=4, theta=theta))
    theo = (theta**2) * np.asarray(fgn_autocovariance(jnp.arange(5), 0.75))
    np.testing.assert_allclose(cod, theo, atol=0.08)


def test_flom_stability_vs_divergence() -> None:
    """For alpha=1.2, FLOM stabilizes for p=0.6 < 1.2 while drifting upward for p=2.0 > 1.2."""
    xs = sample_alpha_stable(make_key(42), (16384,), alpha=1.2, beta=0.0, scale=1.0)
    flom = np.asarray(
        TARGET.flom_dispersion_curve(xs, jnp.asarray([0.6, 2.0], dtype=jnp.float64), sample_sizes=(256, 1024, 4096, 16384))
    )
    ratio_stable = float(flom[0, -1] / flom[0, 0])
    ratio_div = float(flom[1, -1] / flom[1, 0])
    assert 0.5 < ratio_stable < 1.6, f"FLOM p=0.6 unexpectedly drifted: {ratio_stable}"
    assert ratio_div > 2.0, f"Second moment p=2.0 did not grow for alpha=1.2: {ratio_div}"

    lfsm = sample_lfsm_fft(make_key(7), 256, hurst=0.75, alpha=1.4, mesh=2, trunc=64)
    assert lfsm.shape == (256,) and float(lfsm[0]) == 0.0 and bool(jnp.all(jnp.isfinite(lfsm)))
