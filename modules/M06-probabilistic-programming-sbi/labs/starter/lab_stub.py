"""Learner-facing starter stub for M6: Differentiable Probabilistic Programming & Inference."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax


def diagnose_hmc_heavy_tail_ergodicity(
    key: jax.Array,
    *,
    n_samples: int = 500,
    n_warmup: int = 250,
) -> dict[str, Any]:
    """Compare BlackJAX NUTS mixing on Gaussian N(0, 1) vs. Cauchy(0, 1)."""
    raise NotImplementedError("TODO(M6): implement BlackJAX NUTS heavy-tail ergodicity diagnostic.")


def compare_pathwise_vs_score_elbo_grad(
    key: jax.Array,
    mu: float = 0.5,
    log_sigma: float = -0.2,
    *,
    n_mc: int = 512,
    n_trials: int = 20,
) -> dict[str, Any]:
    """Compare pathwise vs. REINFORCE ELBO gradient variance and run NumPyro SVI."""
    raise NotImplementedError("TODO(M6): implement pathwise vs. score-function ELBO gradient audit.")


def run_hierarchical_sbc_benchmark(
    key: jax.Array,
    *,
    n_sbc: int = 120,
    n_posterior: int = 99,
) -> dict[str, Any]:
    """Audit conjugate Normal-Normal and Equinox NPE posteriors via SBC rank uniformity."""
    raise NotImplementedError("TODO(M6): implement SBC rank-uniformity benchmark.")


def run_tempered_smc_1d(
    key: jax.Array,
    log_lik_fn: Callable[[jax.Array], jax.Array],
    prior_sampler: Callable[[jax.Array, int], jax.Array],
    *,
    n_particles: int = 400,
    n_temps: int = 8,
    rw_scale: float = 0.25,
) -> dict[str, Any]:
    """Run incremental log-space tempered SMC with RWM rejuvenation."""
    raise NotImplementedError("TODO(M6): implement tempered SMC sampler.")
