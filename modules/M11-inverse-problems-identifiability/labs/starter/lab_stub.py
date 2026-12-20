"""Backward-faded starter lab for M11: Inverse Problems, Identifiability & Scientific Validation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import numpy as np


def run_prewrapped_sbi(
    prior_sampler: Callable[[jax.Array, int], jax.Array],
    simulator: Callable[[jax.Array, jax.Array], jax.Array],
    observation: jax.Array,
    config: Any = None,
) -> dict[str, Any]:
    """Train amortized Equinox Gaussian NPE (or ABC) and return posterior draws."""
    raise NotImplementedError("TODO(M11): implement standardized Equinox NPE trained with Optax Adam NLL.")


def compute_profile_likelihood_ridge(
    observed_summary: np.ndarray | jax.Array,
    *,
    grid_h: np.ndarray,
    grid_alpha: np.ndarray,
    fixed_sigma: float = 0.90,
    use_shuffle_summary: bool = False,
) -> dict[str, Any]:
    """Compute 2D profile NLL map over (H, alpha) exposing d = H - 1/alpha ridge."""
    raise NotImplementedError("TODO(M11): evaluate Gaussian summary NLL with vs without shuffle/FLOM summaries.")


def run_sbc_calibration(
    npe_bundle: dict[str, Any],
    prior_sampler: Callable[[jax.Array, int], jax.Array],
    simulator: Callable[[jax.Array, jax.Array], jax.Array],
    *,
    n_sbc: int = 120,
    n_posterior: int = 99,
    seed: int = 42,
) -> dict[str, Any]:
    """Run SBC rank-uniformity KS/chi2 and 50%/90% CI coverage audit."""
    raise NotImplementedError("TODO(M11): compute Talts et al. ranks and call sbc_rank_uniformity_pvalue.")
