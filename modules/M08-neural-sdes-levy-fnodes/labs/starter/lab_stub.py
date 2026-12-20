"""Learner-facing starter stub for M8: Neural SDEs, CDEs, Levy-SDEs & Fractional Neural Models."""

from __future__ import annotations

from typing import Any

import jax


def euler_maruyama_order_study(
    key: jax.Array,
    *,
    mu: float = 1.0,
    sigma: float = 0.7,
    s0: float = 1.0,
    t1: float = 1.0,
    n_paths: int = 8192,
) -> dict[str, Any]:
    """Measure Euler-Maruyama strong (~0.5) and weak (~1.0) orders on coupled antithetic GBM paths."""
    raise NotImplementedError("TODO(M8): implement coupled antithetic Euler-Maruyama order study.")


def jump_girsanov_guard(*, alpha: float, has_jumps: bool = False) -> None:
    """Reject Brownian Girsanov / Gaussian path-space KL for alpha < 2.0 or jump dynamics."""
    raise NotImplementedError("TODO(M8): implement jump_girsanov_guard raising ValueError.")


def ecf_flom_loss(
    pred_samples: jax.Array,
    target_samples: jax.Array,
    *,
    p: float = 0.6,
    eps: float = 1e-4,
    n_freqs: int = 16,
) -> jax.Array:
    """Compute smooth differentiable ECF + FLOM loss with finite grads for alpha < 2."""
    raise NotImplementedError("TODO(M8): implement smooth ECF + FLOM loss.")


def run_anomalous_diffusion_ablation(key: jax.Array, *, n_samples: int = 96, n_steps: int = 30) -> dict[str, Any]:
    """Compare NeuralSDE, LevyNeuralSDE, and CaputoFNODE on heavy-tailed anomalous diffusion."""
    raise NotImplementedError("TODO(M8): implement anomalous diffusion ablation.")
