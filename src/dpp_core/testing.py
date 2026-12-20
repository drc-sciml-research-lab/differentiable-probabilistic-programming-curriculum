"""Numerical gradient, convergence-slope, and SBC calibration assertions."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.test_util import check_grads
from scipy import stats


def complex_step_grad(
    fn: Callable[[jax.Array], jax.Array],
    x: jax.Array | float,
    h: float = 1e-20,
) -> jax.Array:
    """Estimate derivative of a real-analytic scalar function via complex step.

    Avoids subtractive cancellation (Squire & Trapp, 1998). Valid only for
    real-analytic functions free of non-holomorphic branches (``abs``, ``max``,
    ReLU, or real-valued comparisons). Use ``assert_grads_match`` otherwise.
    """
    x_arr = jnp.asarray(x, dtype=jnp.float64)
    z = x_arr.astype(jnp.complex128) + 1j * h
    out = fn(z)
    return jnp.imag(out) / h


def assert_grads_match(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    *,
    order: int = 1,
    modes: tuple[str, ...] = ("fwd", "rev"),
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> None:
    """Verify forward/reverse AD derivatives against directional finite differences."""
    check_grads(fn, args, order=order, modes=list(modes), atol=atol, rtol=rtol)


def fit_loglog_slope(x: np.ndarray | jax.Array, y: np.ndarray | jax.Array) -> tuple[float, float]:
    """Fit ordinary least-squares slope and intercept of ``log2(y)`` vs ``log2(x)``."""
    lx = np.log2(np.asarray(x, dtype=np.float64))
    ly = np.log2(np.asarray(y, dtype=np.float64))
    if lx.size < 2 or not (np.all(np.isfinite(lx)) and np.all(np.isfinite(ly))):
        raise ValueError("Inputs to fit_loglog_slope must be positive, finite, and length >= 2.")
    slope, intercept = np.polyfit(lx, ly, deg=1)
    return float(slope), float(intercept)


def assert_convergence_rate(
    step_sizes: np.ndarray | jax.Array,
    errors: np.ndarray | jax.Array,
    expected_order: float,
    *,
    tol: float = 0.2,
) -> float:
    """Assert empirical log-log convergence slope matches ``expected_order``."""
    slope, _ = fit_loglog_slope(step_sizes, errors)
    if abs(slope - expected_order) > tol:
        raise AssertionError(
            f"Empirical convergence order {slope:.4f} differs from expected "
            f"{expected_order:.4f} by more than tolerance {tol:.4f}."
        )
    return slope


def sbc_rank_uniformity_pvalue(
    ranks: np.ndarray | jax.Array,
    max_rank: int,
    *,
    num_bins: int = 10,
) -> dict[str, float]:
    """Evaluate Simulation-Based Calibration rank uniformity via chi-square and KS.

    Args:
        ranks: Integer ranks in ``[0, max_rank]`` from ``N_sims`` SBC draws.
        max_rank: Number of posterior draws ``L`` per simulation.
        num_bins: Equal-width histogram bin count for chi-square check.
    """
    r = np.asarray(ranks, dtype=np.float64)
    if r.size < 10 or max_rank < 1:
        raise ValueError("Need at least 10 ranks and max_rank >= 1 for SBC check.")
    if np.any((r < 0) | (r > max_rank)):
        raise ValueError(f"Ranks must lie in [0, {max_rank}].")

    u = (r + 0.5) / (max_rank + 1.0)
    ks_res = stats.kstest(u, "uniform")
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    counts, _ = np.histogram(u, bins=edges)
    expected = np.full(num_bins, r.size / num_bins, dtype=np.float64)
    chi2_res = stats.chisquare(counts, f_exp=expected)
    return {
        "ks_stat": float(ks_res.statistic),
        "ks_pvalue": float(ks_res.pvalue),
        "chi2_stat": float(chi2_res.statistic),
        "chi2_pvalue": float(chi2_res.pvalue),
    }
