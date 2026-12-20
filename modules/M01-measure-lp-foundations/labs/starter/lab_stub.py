"""Backward-faded starter lab for M1: Measure, Integration & L^p Foundations.

Grade your implementation with:
  DPP_GRADE_STARTER=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v \
    modules/M01-measure-lp-foundations/tests/test_m01.py
"""

from __future__ import annotations

import jax


def require_float64(x: jax.Array | None = None, *, name: str = "input") -> None:
    """Enforce ADR-0003 float64 precision policy."""
    raise NotImplementedError("TODO(M1): raise ValueError if jax_enable_x64 is False or dtype != float64/complex128.")


def stable_characteristic_function(
    t: jax.Array,
    alpha: float | jax.Array,
    beta: float | jax.Array = 0.0,
    scale: float | jax.Array = 1.0,
    loc: float | jax.Array = 0.0,
) -> jax.Array:
    """Compute exact Nolan S^0 characteristic function with double-where guard at alpha == 1."""
    raise NotImplementedError("TODO(M1): implement Nolan S^0 CF with double-where alpha_safe masking.")


def gil_pelaez_pdf(
    x: jax.Array,
    alpha: float | jax.Array,
    beta: float | jax.Array = 0.0,
    scale: float | jax.Array = 1.0,
    loc: float | jax.Array = 0.0,
    *,
    t_max: float = 40.0,
    n_quad: int = 2048,
) -> jax.Array:
    """Invert Nolan S^0 CF to PDF via float64 composite midpoint quadrature."""
    raise NotImplementedError("TODO(M1): implement (1/pi) int Re[exp(-itx) phi(t)] dt using midpoint rule.")


def gil_pelaez_cdf(
    x: jax.Array,
    alpha: float | jax.Array,
    beta: float | jax.Array = 0.0,
    scale: float | jax.Array = 1.0,
    loc: float | jax.Array = 0.0,
    *,
    t_max: float = 40.0,
    n_quad: int = 2048,
) -> jax.Array:
    """Compute CDF via Gil-Pelaez (1951) midpoint quadrature."""
    raise NotImplementedError("TODO(M1): implement 0.5 - (1/pi) int Im[exp(-itx) phi(t)] / t dt.")


def fft_cf_invert_pdf(
    alpha: float | jax.Array,
    beta: float | jax.Array = 0.0,
    scale: float | jax.Array = 1.0,
    loc: float | jax.Array = 0.0,
    *,
    n_grid: int = 4096,
    dx: float = 0.05,
) -> tuple[jax.Array, jax.Array]:
    """Invert Nolan S^0 CF onto a centered spatial grid via float64 FFT."""
    raise NotImplementedError("TODO(M1): implement centered alternating-sign FFT inversion.")


def estimate_ccdf_tail_slope(
    x_samples: jax.Array,
    *,
    q_low: float = 0.80,
    q_high: float = 0.985,
    n_bins: int = 24,
) -> dict[str, jax.Array]:
    """Estimate Pareto tail exponent alpha_hat via log-log CCDF OLS regression."""
    raise NotImplementedError("TODO(M1): fit -slope of log P(|X| > t) vs log t on upper quantiles.")


def estimate_hill_tail_exponent(x_samples: jax.Array, *, k_fraction: float = 0.08) -> jax.Array:
    """Estimate tail index via the Hill (1975) estimator."""
    raise NotImplementedError("TODO(M1): implement 1 / mean(log(X_(i) / X_(k+1))).")
