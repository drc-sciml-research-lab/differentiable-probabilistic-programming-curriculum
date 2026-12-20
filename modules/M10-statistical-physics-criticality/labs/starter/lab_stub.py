"""Backward-faded starter lab for M10: Statistical Physics, Criticality & Neural Dynamics."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np


def csn_powerlaw_audit(sizes: np.ndarray | jax.Array, *, x_min: float | None = None) -> dict[str, float]:
    """Clauset-Shalizi-Newman power-law MLE, KS fit, and Vuong LLR tests."""
    raise NotImplementedError("TODO(M10): implement CSN tau MLE and Vuong LLR vs exponential & lognormal.")


def estimate_branching_naive_and_mr(
    activity: np.ndarray | jax.Array,
    *,
    max_lag: int = 15,
) -> dict[str, Any]:
    """Compare naive lag-1 sigma estimator against Wilting-Priesemann MR (skipping k=0)."""
    raise NotImplementedError("TODO(M10): fit log(r_k) vs k strictly on contiguous positive lags k >= 1.")


def criticality_mimicry_audit(key: jax.Array, signal: np.ndarray | jax.Array) -> dict[str, Any]:
    """Unified M9+M10 diagnostic separating critical branching from heavy-tail mimicry."""
    raise NotImplementedError("TODO(M10): combine shuffle test (M9) with MR branching estimate (M10).")
