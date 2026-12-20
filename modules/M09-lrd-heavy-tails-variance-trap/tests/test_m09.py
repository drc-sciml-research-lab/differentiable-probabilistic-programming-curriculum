"""Automated verification suite for M9: Long-Range Dependence, Heavy Tails & The Variance Trap.

By default verifies the reference pure-JAX float64 kernels in ``src/dpp_core/``.
Set ``DPP_GRADE_STARTER=1`` to grade a learner's implementation in ``labs/starter/lab_stub.py``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from dpp_core.prng import make_key, split_keys
from dpp_core.processes import sample_alpha_stable, sample_fgn_davies_harte, sample_lfsn_fft

jax.config.update("jax_enable_x64", True)

MOD_DIR = Path(__file__).resolve().parents[1]
STARTER_PATH = MOD_DIR / "labs" / "starter" / "lab_stub.py"


def _load_target() -> Any:
    if os.environ.get("DPP_GRADE_STARTER") == "1":
        spec = importlib.util.spec_from_file_location("m09_starter_under_test", STARTER_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["m09_starter_under_test"] = mod
        spec.loader.exec_module(mod)
        return mod
    from dpp_core import estimators

    return estimators


TARGET = _load_target()


def test_fgn_unbiased_recovery() -> None:
    """Both classical DFA-1 and db3 log-abs wavelet recover Gaussian fGn H unbiasedly."""
    scales = (16, 32, 64, 128, 256, 512)
    for idx, true_h in enumerate((0.30, 0.50, 0.75)):
        keys = split_keys(make_key(1000 + idx), 12)
        xs = jax.vmap(lambda k, h=true_h: sample_fgn_davies_harte(k, 4096, h))(keys)
        h_dfa = np.asarray(jax.vmap(lambda x: TARGET.estimate_hurst_dfa(x, scales=scales))(xs))
        h_wav = np.asarray(
            jax.vmap(lambda x: TARGET.estimate_hurst_wavelet_logabs(x, min_level=2, max_level=7))(xs)
        )
        assert abs(float(np.median(h_dfa)) - true_h) < 0.06, f"DFA biased at H={true_h}: {h_dfa}"
        assert abs(float(np.median(h_wav)) - true_h) < 0.07, f"Wavelet biased at H={true_h}: {h_wav}"


def test_iid_alpha_stable_false_lrd_flag() -> None:
    """i.i.d. alpha=1.3 exhibits h(2)~0.5, crossover h(0.6)~1/alpha vs h(3)~1/3, and |d_hat|<0.08."""
    alpha = 1.3
    keys = split_keys(make_key(2026), 24)
    xs = jax.vmap(lambda k: sample_alpha_stable(k, (4096,), alpha=alpha, beta=0.0, scale=1.0))(keys)
    scales = (16, 32, 64, 128, 256, 512)
    qs = jnp.asarray([0.6, 2.0, 3.0], dtype=jnp.float64)

    h_mat = np.asarray(jax.vmap(lambda x: TARGET.estimate_hurst_mfdfa(x, scales=scales, qs=qs))(xs))
    med = np.median(h_mat, axis=0)
    # Variance trap: h(0.6) ~ 1/1.3 (0.769), h(2) ~ 0.50, h(3) ~ 0.333
    assert abs(med[0] - 1.0 / alpha) < 0.09, f"h(0.6) mismatch: {med[0]}"
    assert abs(med[1] - 0.50) < 0.08, f"DFA variance trap h(2) mismatch: {med[1]}"
    assert abs(med[2] - 1.0 / 3.0) < 0.10, f"Tail h(3) mismatch: {med[2]}"

    shuf_keys = split_keys(make_key(3030), 24)
    diag = jax.vmap(lambda k, x: TARGET.diagnose_false_lrd_via_shuffle(k, x, min_level=2, max_level=7, n_shuffles=6))(
        shuf_keys, xs
    )
    med_d = float(np.median(np.asarray(diag["d_hat"])))
    assert abs(med_d) < 0.08, f"False LRD not flagged: median d_hat={med_d}"
    assert float(np.mean(np.asarray(diag["is_false_lrd"]))) >= 0.5


def test_mfdfa_crossover_theoretical_match() -> None:
    """LFSM (alpha=1.4, H=0.80) matches exact theoretical h(q) crossover and separates d > 0."""
    from dpp_core.estimators import theoretical_mfdfa_hq

    alpha = 1.4
    true_h = 0.80
    qs = jnp.asarray([0.5, 1.0, 2.0, 4.0], dtype=jnp.float64)
    scales = (16, 32, 64, 128, 256, 512)
    keys = split_keys(make_key(4040), 24)
    xs = jax.vmap(lambda k: sample_lfsn_fft(k, 4096, hurst=true_h, alpha=alpha, mesh=4, trunc=256))(keys)

    h_mat = np.asarray(jax.vmap(lambda x: TARGET.estimate_hurst_mfdfa(x, scales=scales, qs=qs))(xs))
    med = np.median(h_mat, axis=0)
    theo = np.asarray(theoretical_mfdfa_hq(qs, true_h, alpha))
    np.testing.assert_allclose(med, theo, atol=0.12)

    shuf_keys = split_keys(make_key(5050), 24)
    diag = jax.vmap(lambda k, x: TARGET.diagnose_false_lrd_via_shuffle(k, x, min_level=2, max_level=7, n_shuffles=6))(
        shuf_keys, xs
    )
    assert float(np.median(np.asarray(diag["d_hat"]))) > 0.03


def test_trend_invariance_db3_wavelet() -> None:
    """Adding a strong linear trend to increments leaves db3 log-abs wavelet H_hat unchanged."""
    x = sample_lfsn_fft(make_key(777), 2048, hurst=0.75, alpha=1.6, mesh=4, trunc=128)
    t = jnp.arange(2048, dtype=jnp.float64) - 1024.0
    x_trended = x + 0.05 * t
    h_clean = float(TARGET.estimate_hurst_wavelet_logabs(x, min_level=2, max_level=6))
    h_trend = float(TARGET.estimate_hurst_wavelet_logabs(x_trended, min_level=2, max_level=6))
    np.testing.assert_allclose(h_clean, h_trend, atol=1e-9)


def test_vmap_and_finite_gradients_alpha_lt_2() -> None:
    """Smooth Besov/FLOM estimator supports vmap batching and finite AD gradients at alpha=1.4."""
    alpha = 1.4
    keys = split_keys(make_key(888), 4)
    xs = jax.vmap(lambda k: sample_lfsn_fft(k, 1024, hurst=0.75, alpha=alpha, mesh=2, trunc=64))(keys)
    hs = jax.vmap(lambda x: TARGET.estimate_besov_flom_hurst(x, p=0.8, min_level=2, max_level=5))(xs)
    assert hs.shape == (4,)
    assert np.all(np.isfinite(np.asarray(hs)))

    grad_x = jax.grad(lambda z: TARGET.estimate_besov_flom_hurst(z, p=0.8, min_level=2, max_level=5))(xs[0])
    assert grad_x.shape == xs[0].shape
    assert np.all(np.isfinite(np.asarray(grad_x)))


def test_reproducible_grid_checksum() -> None:
    """vmap-vectorised (H, alpha) grid produces deterministic identical SHA-256 across runs."""
    def _eval_grid() -> np.ndarray:
        grid_keys = split_keys(make_key(9001), 4)
        params = jnp.asarray([[0.70, 2.0], [0.75, 1.8], [0.71, 1.4], [0.80, 1.4]], dtype=jnp.float64)

        def _cell(k: jax.Array, hp: jax.Array) -> jax.Array:
            x = sample_lfsn_fft(k, 1024, hurst=hp[0], alpha=hp[1], mesh=2, trunc=64)
            h_dfa = TARGET.estimate_hurst_dfa(x, scales=(16, 32, 64, 128))
            h_wav = TARGET.estimate_hurst_wavelet_logabs(x, min_level=2, max_level=5)
            return jnp.stack([h_dfa, h_wav])

        return np.asarray(jax.vmap(_cell)(grid_keys, params))

    run1 = _eval_grid()
    run2 = _eval_grid()
    sha1 = hashlib.sha256(run1.tobytes()).hexdigest()
    sha2 = hashlib.sha256(run2.tobytes()).hexdigest()
    assert sha1 == sha2
    assert np.all(np.isfinite(run1))
