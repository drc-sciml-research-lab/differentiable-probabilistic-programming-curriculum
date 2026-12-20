"""Backward-faded starter lab for M4: Numerical Analysis, Stiff Solvers & Differentiable ODEs."""

from __future__ import annotations

from typing import Any


def compare_explicit_vs_implicit_stiff(*, stiffness: float = 100.0, dt: float = 0.05, t1: float = 1.0) -> dict[str, Any]:
    """Solve Prothero-Robinson stiff ODE comparing explicit Euler vs. L-stable Kvaerno3."""
    raise NotImplementedError("TODO(M4): solve y' = -lam*(y - cos t) - sin t with Euler and Kvaerno3 in Diffrax.")


def measure_solver_convergence_order(
    solver_name: str,
    dts: tuple[float, ...] = (0.1, 0.05, 0.025, 0.0125),
    *,
    t1: float = 1.0,
) -> dict[str, Any]:
    """Measure global convergence order via log-log slope regression."""
    raise NotImplementedError("TODO(M4): run constant-step Diffrax solves across dts and fit log-log slope.")


def compare_diffrax_adjoints(theta: float = 1.2, *, stiffness: float = 30.0, t1: float = 1.0) -> dict[str, Any]:
    """Compare RecursiveCheckpointAdjoint, BacksolveAdjoint, and ImplicitAdjoint against exact gradients."""
    raise NotImplementedError("TODO(M4): differentiate stiff 2D cascade and steady-state event in Diffrax.")
