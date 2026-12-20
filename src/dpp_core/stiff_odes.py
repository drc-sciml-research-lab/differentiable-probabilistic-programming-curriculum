"""Pure-JAX & Diffrax stiff ODE stability, convergence-order, and adjoint comparison utilities (M4)."""

from __future__ import annotations

from typing import Any

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx

from dpp_core.testing import fit_loglog_slope


def _kvaerno3_fixed() -> dfx.Kvaerno3:
    return dfx.Kvaerno3(root_finder=dfx.VeryChord(rtol=1e-10, atol=1e-12, norm=optx.max_norm))


def compare_explicit_vs_implicit_stiff(
    *,
    stiffness: float = 100.0,
    dt: float = 0.05,
    t1: float = 1.0,
) -> dict[str, Any]:
    """Solve Prothero-Robinson stiff ODE ``y' = -lam*(y - cos t) - sin t``, exact ``y(t) = cos t``.

    At ``lam = 100, dt = 0.05``, explicit Euler violates ``dt <= 2 / lam = 0.02`` and explodes,
    while L-stable ``Kvaerno3`` tracks ``cos(t)`` smoothly across the entire interval.
    """
    lam = jnp.asarray(stiffness, dtype=jnp.float64)
    term = dfx.ODETerm(lambda t, y, _: -lam * (y - jnp.cos(t)) - jnp.sin(t))
    ts = jnp.linspace(0.0, t1, int(round(t1 / dt)) + 1, dtype=jnp.float64)
    saveat = dfx.SaveAt(ts=ts)
    y0 = jnp.asarray(1.0, dtype=jnp.float64)

    sol_euler = dfx.diffeqsolve(
        term, dfx.Euler(), t0=0.0, t1=t1, dt0=dt, y0=y0, saveat=saveat, max_steps=10000
    )
    sol_kv = dfx.diffeqsolve(
        term,
        _kvaerno3_fixed(),
        t0=0.0,
        t1=t1,
        dt0=dt,
        y0=y0,
        saveat=saveat,
        stepsize_controller=dfx.ConstantStepSize(),
        max_steps=10000,
    )
    exact = jnp.cos(ts)
    err_euler = float(jnp.max(jnp.abs(sol_euler.ys - exact)))
    err_kv = float(jnp.max(jnp.abs(sol_kv.ys - exact)))
    return {
        "ts": np.asarray(ts),
        "exact": np.asarray(exact),
        "y_euler": np.asarray(sol_euler.ys),
        "y_kvaerno3": np.asarray(sol_kv.ys),
        "max_err_euler": err_euler,
        "max_err_kvaerno3": err_kv,
        "euler_stability_limit": 2.0 / float(stiffness),
    }


def _exact_linear_forced(t: jax.Array) -> jax.Array:
    """Exact solution of ``y' = -y + sin(2 t), y(0) = 1``."""
    return 1.4 * jnp.exp(-t) + 0.2 * jnp.sin(2.0 * t) - 0.4 * jnp.cos(2.0 * t)


def measure_solver_convergence_order(
    solver_name: str,
    dts: tuple[float, ...] = (0.1, 0.05, 0.025, 0.0125),
    *,
    t1: float = 1.0,
) -> dict[str, Any]:
    """Measure global empirical convergence order of ``euler``, ``heun``, or ``kvaerno3``."""
    solvers = {
        "euler": dfx.Euler(),
        "heun": dfx.Heun(),
        "kvaerno3": _kvaerno3_fixed(),
    }
    if solver_name not in solvers:
        raise ValueError(f"Unsupported solver {solver_name!r}; expected one of {tuple(solvers)}.")
    solver = solvers[solver_name]
    term = dfx.ODETerm(lambda t, y, _: -y + jnp.sin(2.0 * t))
    y0 = jnp.asarray(1.0, dtype=jnp.float64)
    y_exact = float(_exact_linear_forced(jnp.asarray(t1, dtype=jnp.float64)))

    errs = []
    for dt in dts:
        sol = dfx.diffeqsolve(
            term,
            solver,
            t0=0.0,
            t1=t1,
            dt0=float(dt),
            y0=y0,
            stepsize_controller=dfx.ConstantStepSize(),
            max_steps=10000,
        )
        errs.append(abs(float(sol.ys[0]) - y_exact))

    slope, intercept = fit_loglog_slope(np.asarray(dts, dtype=np.float64), np.asarray(errs, dtype=np.float64))
    return {
        "solver": solver_name,
        "dts": np.asarray(dts, dtype=np.float64),
        "errors": np.asarray(errs, dtype=np.float64),
        "order": slope,
        "intercept": intercept,
    }


def _analytic_stiff_y2(theta: jax.Array, lam: float, t1: float) -> jax.Array:
    """Exact ``y_2(t_1)`` for ``y_1' = -theta*y_1, y_2' = -lam*(y_2 - y_1), y(0) = (1, 0)``."""
    return (lam / (lam - theta)) * (jnp.exp(-theta * t1) - jnp.exp(-lam * t1))


def compare_diffrax_adjoints(
    theta: float = 1.2,
    *,
    stiffness: float = 30.0,
    t1: float = 1.0,
) -> dict[str, Any]:
    """Compare ``RecursiveCheckpointAdjoint``, ``BacksolveAdjoint``, and ``ImplicitAdjoint``.

    Uses the 2D stiff cascade ``y_1' = -theta y_1, y_2' = -lam (y_2 - y_1)`` for trajectory
    adjoints (exact analytic gradient available) and the steady-state algebraic equilibrium
    ``z* = tanh(0.4 z* + theta)`` for Diffrax ``ImplicitAdjoint``.
    """
    th = jnp.asarray(theta, dtype=jnp.float64)
    lam = float(stiffness)
    g_exact = float(jax.grad(lambda a: _analytic_stiff_y2(a, lam, t1))(th))

    def _vf(t: jax.Array, y: jax.Array, args: jax.Array) -> jax.Array:
        return jnp.stack([-args * y[0], -lam * (y[1] - y[0])])

    term = dfx.ODETerm(_vf)
    y0 = jnp.asarray([1.0, 0.0], dtype=jnp.float64)
    ctrl = dfx.PIDController(rtol=1e-7, atol=1e-9)

    def _solve_with(adj: dfx.AbstractAdjoint, a: jax.Array) -> jax.Array:
        sol = dfx.diffeqsolve(
            term,
            dfx.Kvaerno3(),
            t0=0.0,
            t1=t1,
            dt0=0.02,
            y0=y0,
            args=a,
            stepsize_controller=ctrl,
            adjoint=adj,
            max_steps=20000,
        )
        return sol.ys[0, 1]

    g_rec = float(jax.grad(lambda a: _solve_with(dfx.RecursiveCheckpointAdjoint(), a))(th))
    g_back = float(jax.grad(lambda a: _solve_with(dfx.BacksolveAdjoint(), a))(th))

    # Steady-state equilibrium via Diffrax ImplicitAdjoint (exact scalar target z* = -a*0.5 + 1.0)
    def _ss_loss(a: jax.Array) -> jax.Array:
        ss_term = dfx.ODETerm(lambda t, y, arg: -2.0 * (y - (0.3 * arg + 0.5)))
        sol = dfx.diffeqsolve(
            ss_term,
            dfx.Kvaerno3(),
            t0=0.0,
            t1=jnp.inf,
            dt0=0.05,
            y0=jnp.asarray(0.0, dtype=jnp.float64),
            args=a,
            stepsize_controller=dfx.PIDController(rtol=1e-7, atol=1e-9),
            event=dfx.Event(dfx.steady_state_event(rtol=1e-7, atol=1e-9)),
            adjoint=dfx.ImplicitAdjoint(),
            max_steps=10000,
        )
        return sol.ys[0]

    g_imp = float(jax.grad(_ss_loss)(th))
    g_imp_exact = 0.3

    return {
        "grad_exact": g_exact,
        "grad_recursive": g_rec,
        "grad_backsolve": g_back,
        "bias_recursive": abs(g_rec - g_exact),
        "bias_backsolve": abs(g_back - g_exact),
        "grad_implicit": g_imp,
        "grad_implicit_exact": g_imp_exact,
        "bias_implicit": abs(g_imp - g_imp_exact),
        "stiffness": lam,
    }
