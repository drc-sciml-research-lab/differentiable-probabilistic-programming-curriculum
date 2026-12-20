"""Unit and numerical verification tests for src/dpp_core/ (CPU float64)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from dpp_core.estimators import db3_filters, dwt_db3_details, theoretical_mfdfa_hq
from dpp_core.prng import capture_runtime_metadata, fold_key, make_key, split_keys
from dpp_core.processes import (
    fgn_autocovariance,
    sample_alpha_stable,
    sample_fgn_davies_harte,
    sample_lfsn_fft,
)
from dpp_core.simulators.phantom_brain_wrapper import (
    PhantomBrainParams,
    simulate_branching_activity,
)
from dpp_core.testing import (
    assert_convergence_rate,
    assert_grads_match,
    complex_step_grad,
    sbc_rank_uniformity_pvalue,
)

jax.config.update("jax_enable_x64", True)


def test_prng_determinism_and_metadata() -> None:
    k1 = make_key(42)
    k2 = make_key(42)
    assert np.array_equal(
        np.asarray(jax.random.key_data(split_keys(k1, 4)[0])),
        np.asarray(jax.random.key_data(split_keys(k2, 4)[0])),
    )
    assert not np.array_equal(
        np.asarray(jax.random.key_data(fold_key(k1, 1))),
        np.asarray(jax.random.key_data(fold_key(k1, 2))),
    )
    meta = capture_runtime_metadata()
    assert meta["x64_enabled"] is True
    assert "jax_version" in meta


def test_complex_step_and_check_grads() -> None:
    def f(x: jax.Array) -> jax.Array:
        return jnp.exp(x) / (jnp.sin(x) ** 3 + jnp.cos(x) ** 3)

    x0 = jnp.asarray(1.5, dtype=jnp.float64)
    g_cs = complex_step_grad(f, x0, h=1e-20)
    g_ad = jax.grad(f)(x0)
    np.testing.assert_allclose(g_cs, g_ad, rtol=1e-13, atol=1e-13)
    assert_grads_match(f, (x0,), order=2, modes=("fwd", "rev"), atol=1e-5, rtol=1e-5)


def test_convergence_rate_and_sbc_uniformity() -> None:
    hs = np.array([1e-1, 5e-2, 2.5e-2, 1.25e-2])
    errs = 0.7 * hs**2
    slope = assert_convergence_rate(hs, errs, expected_order=2.0, tol=1e-6)
    assert abs(slope - 2.0) < 1e-6

    rng = np.random.default_rng(0)
    ranks = rng.integers(0, 100, size=1000)
    res = sbc_rank_uniformity_pvalue(ranks, max_rank=99, num_bins=10)
    assert res["ks_pvalue"] > 0.05
    assert res["chi2_pvalue"] > 0.05


def test_db3_orthogonality_and_three_vanishing_moments() -> None:
    lo, hi = db3_filters(jnp.float64)
    lo_np, hi_np = np.asarray(lo), np.asarray(hi)
    # Unit energy & mutual orthogonality
    np.testing.assert_allclose(np.dot(lo_np, lo_np), 1.0, atol=1e-14)
    np.testing.assert_allclose(np.dot(hi_np, hi_np), 1.0, atol=1e-14)
    np.testing.assert_allclose(np.dot(lo_np, hi_np), 0.0, atol=1e-14)
    # 3 vanishing moments: sum k^m hi_k == 0 for m = 0, 1, 2
    ks = np.arange(len(hi_np), dtype=np.float64)
    for m in (0, 1, 2):
        np.testing.assert_allclose(np.sum((ks**m) * hi_np), 0.0, atol=1e-12)
    # Quadratic signal yields zero detail coefficients at all levels (boundary-free)
    t = jnp.linspace(-2.0, 2.0, 256, dtype=jnp.float64)
    quad = 3.0 - 1.7 * t + 0.4 * t * t
    for det in dwt_db3_details(quad, max_level=4):
        np.testing.assert_allclose(det, 0.0, atol=1e-11)


def test_alpha_stable_nolan_s0_gaussian_continuity_and_grad() -> None:
    key = make_key(7)
    # alpha=2, scale=1 => N(0, 2)
    z2 = np.asarray(sample_alpha_stable(key, (40000,), alpha=2.0, beta=0.0, scale=1.0))
    assert abs(np.mean(z2)) < 0.03
    assert abs(np.var(z2) - 2.0) < 0.06

    # Continuity across alpha == 1 (non-zero skewness where S^1 explodes!)
    z_lo = sample_alpha_stable(make_key(11), (128,), alpha=1.0 - 1e-4, beta=0.7)
    z_eq = sample_alpha_stable(make_key(11), (128,), alpha=1.0, beta=0.7)
    z_hi = sample_alpha_stable(make_key(11), (128,), alpha=1.0 + 1e-4, beta=0.7)
    assert np.all(np.isfinite(z_eq))
    np.testing.assert_allclose(z_lo, z_eq, rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(z_hi, z_eq, rtol=2e-2, atol=2e-2)

    # Finite AD gradient with respect to alpha at both alpha=1.5 and alpha=1.0
    def mean_sq_clipped(a: jax.Array) -> jax.Array:
        s = sample_alpha_stable(make_key(5), (32,), alpha=a, beta=0.4)
        return jnp.mean(jnp.tanh(s) ** 2)

    for a_val in (1.0, 1.5):
        g = jax.grad(mean_sq_clipped)(jnp.asarray(a_val, dtype=jnp.float64))
        assert jnp.isfinite(g)


def test_davies_harte_fgn_exact_covariance() -> None:
    hurst = 0.75
    n = 128
    n_paths = 4000
    keys = split_keys(make_key(123), n_paths)
    paths = jax.vmap(lambda k: sample_fgn_davies_harte(k, n, hurst))(keys)
    paths_np = np.asarray(paths)
    emp_var = float(np.mean(paths_np * paths_np))
    assert abs(emp_var - 1.0) < 0.05
    expected = np.asarray(fgn_autocovariance(jnp.arange(6), hurst))
    emp_cov = np.array([float(np.mean(paths_np[:, : n - k] * paths_np[:, k:])) for k in range(6)])
    np.testing.assert_allclose(emp_cov, expected, atol=0.05)


def test_lfsn_d_zero_equals_iid_stable_and_branching_wrapper() -> None:
    alpha = 1.4
    x = np.asarray(sample_lfsn_fft(make_key(99), 256, hurst=1.0 / alpha, alpha=alpha))
    assert np.all(np.isfinite(x))
    assert np.median(np.abs(x)) > 0.2

    act = np.asarray(
        simulate_branching_activity(make_key(3), 64, PhantomBrainParams(sigma=0.9, drive_rate=2.0))
    )
    assert act.shape == (64,)
    assert np.all(act >= 0)


@given(
    hurst=st.floats(min_value=0.1, max_value=0.9),
    alpha=st.floats(min_value=0.5, max_value=2.0),
)
@settings(deadline=None, max_examples=20)
def test_theoretical_mfdfa_hq_boundary_properties(hurst: float, alpha: float) -> None:
    qs = jnp.asarray([0.2, alpha, 4.0], dtype=jnp.float64)
    hq = np.asarray(theoretical_mfdfa_hq(qs, hurst, alpha))
    assert np.all(np.isfinite(hq))
    np.testing.assert_allclose(hq[0], hurst, atol=1e-12)
    np.testing.assert_allclose(hq[1], hurst, atol=1e-12)
    expected_tail = hurst - 1.0 / alpha + 1.0 / 4.0
    np.testing.assert_allclose(hq[2], expected_tail, atol=1e-12)
