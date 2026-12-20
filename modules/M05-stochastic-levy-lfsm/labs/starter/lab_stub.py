"""Backward-faded starter lab for M5: Stochastic Processes, Levy/alpha-Stable Laws & LFSM."""

from __future__ import annotations

import jax


def ecf_stable_gof(
    samples: jax.Array,
    alpha: float | jax.Array,
    beta: float | jax.Array = 0.0,
    scale: float | jax.Array = 1.0,
    loc: float | jax.Array = 0.0,
    *,
    t_grid: jax.Array | None = None,
    tol: float = 0.04,
) -> dict[str, jax.Array]:
    """Compare empirical CF against exact Nolan S^0 CF."""
    raise NotImplementedError("TODO(M5): compute empirical mean exp(i t X) vs stable_characteristic_function.")


def sample_fbm_davies_harte(key: jax.Array, n: int, hurst: float | jax.Array) -> jax.Array:
    """Sample anchored fBm via Davies-Harte circulant embedding."""
    raise NotImplementedError("TODO(M5): accumulate Davies-Harte fGn anchored at B_H(0) = 0.")


def empirical_codifference(
    x: jax.Array,
    *,
    max_lag: int = 16,
    theta: float = 1.0,
    eps: float = 1e-12,
) -> jax.Array:
    """Compute sample codifference tau(k; theta) across lags 0..max_lag."""
    raise NotImplementedError("TODO(M5): implement log|phi_{X-Y}| - log|phi_X| - log|phi_Y|.")


def flom_dispersion_curve(
    x: jax.Array,
    p_values: jax.Array,
    *,
    sample_sizes: tuple[int, ...] = (256, 1024, 4096, 16384),
) -> jax.Array:
    """Compute empirical FLOM curves (mean |X|^p)^{1/p} across sample sizes."""
    raise NotImplementedError("TODO(M5): compute prefix (mean |X|^p)^(1/p) for each p and N.")
