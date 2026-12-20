"""Learner-facing starter stub for M9: Long-Range Dependence, Heavy Tails & The Variance Trap.

Guidelines (ADR-0003):
- Keep numerical kernels functionally pure, vmap-compatible, and JIT-safe.
- Enable float64 precision (JAX_ENABLE_X64=1) and use typed jax.random.key splitting.
- Enforce Nolan S^0 parameterization for alpha-stable laws.
"""

from __future__ import annotations

from typing import Any


def estimate_hurst_dfa(
    x: Any,
    scales: tuple[int, ...] = (16, 32, 64, 128, 256, 512),
    *,
    poly_order: int = 1,
) -> Any:
    """Estimate classical L^2 DFA Hurst exponent h(2) on increment series x."""
    raise NotImplementedError("TODO(M9): implement classical DFA-1 estimator in pure JAX.")


def estimate_hurst_mfdfa(
    x: Any,
    scales: tuple[int, ...] = (16, 32, 64, 128, 256, 512),
    qs: Any | None = None,
    *,
    poly_order: int = 1,
) -> Any:
    """Estimate generalized Hurst curve h(q) via MF-DFA (handling q == 0 continuously)."""
    raise NotImplementedError("TODO(M9): implement MF-DFA estimator in pure JAX.")


def estimate_hurst_wavelet_logabs(
    x: Any,
    *,
    min_level: int = 2,
    max_level: int = 7,
    eps: float = 1e-30,
) -> Any:
    """Estimate H via log-absolute db3 wavelet regression on integrated profile Y_t."""
    raise NotImplementedError("TODO(M9): implement db3 log-absolute wavelet estimator.")


def estimate_besov_flom_hurst(
    x: Any,
    p: float | Any,
    *,
    min_level: int = 2,
    max_level: int = 7,
    eps: float = 1e-30,
) -> Any:
    """Estimate smooth FLOM/Besov wavelet scaling exponent s*(p) for moment order p."""
    raise NotImplementedError("TODO(M9): implement smooth Besov/FLOM wavelet estimator.")


def diagnose_false_lrd_via_shuffle(
    key: Any,
    x: Any,
    *,
    min_level: int = 2,
    max_level: int = 7,
    n_shuffles: int = 8,
    d_threshold: float = 0.08,
) -> dict[str, Any]:
    """Return h_orig, h_shuffled, d_hat, alpha_implied, and is_false_lrd flag."""
    raise NotImplementedError("TODO(M9): implement shuffle-based d vs 1/alpha separator.")


def run_experiment(seed: int = 0) -> dict[str, object]:
    """Run the 2D (H, alpha) contamination benchmark grid and return metrics + SHA-256."""
    raise NotImplementedError("TODO(M9): implement vmap-vectorised benchmark heatmap grid.")
