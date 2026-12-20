"""Backward-faded starter lab for M2: Functional-Pure Computing, JAX & Automatic Differentiation."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import jax


def solve_fixed_point_ift(
    theta: jax.Array,
    w_mat: jax.Array,
    x: jax.Array,
    *,
    damping: float = 0.6,
    tol: float = 1e-13,
    max_iter: int = 500,
) -> jax.Array:
    """Solve contraction fixed point with O(1)-memory while_loop and @jax.custom_vjp IFT."""
    raise NotImplementedError("TODO(M2): implement forward while_loop and adjoint fixed-point VJP (I - J_z^T) v = g.")


def count_jit_compilations(fn: Callable[[jax.Array], jax.Array], inputs: Sequence[jax.Array]) -> int:
    """Count XLA trace/compile events across inputs."""
    raise NotImplementedError("TODO(M2): wrap fn in jax.jit incrementing a trace counter inside Python body.")
