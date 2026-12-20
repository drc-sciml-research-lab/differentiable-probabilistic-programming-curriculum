"""Learner-facing starter stub for M7: Fractional Calculus, Memory Kernels & Spectral Methods."""

from __future__ import annotations

from typing import Any

import jax


def mittag_leffler(z: jax.Array | float, beta: float = 0.5, gamma: float = 1.0, *, n_terms: int = 100) -> jax.Array:
    """Evaluate two-parameter Mittag-Leffler function E_{beta, gamma}(z) in float64."""
    raise NotImplementedError("TODO(M7): implement float64 Mittag-Leffler series.")


def gl_fractional_deriv_direct(y: jax.Array, beta: jax.Array | float, dt: float) -> jax.Array:
    """Reference O(N^2) lower-triangular Toeplitz GL fractional derivative."""
    raise NotImplementedError("TODO(M7): implement direct O(N^2) GL derivative.")


def gl_fractional_deriv_fft(y: jax.Array, beta: jax.Array | float, dt: float) -> jax.Array:
    """O(N log N) zero-padded GL FFT derivative with custom reverse-correlation VJP."""
    raise NotImplementedError("TODO(M7): implement FFT GL derivative with @jax.custom_vjp.")


def measure_caputo_l1_orders(
    beta: float = 0.5,
    lam: float = 1.0,
    ns: tuple[int, ...] = (32, 64, 128, 256),
    *,
    t1: float = 1.0,
) -> dict[str, Any]:
    """Compare uniform (r=1) vs. Stynes optimal graded (r=(2-beta)/beta) Caputo L1 orders."""
    raise NotImplementedError("TODO(M7): implement graded Caputo L1 convergence-order study.")
