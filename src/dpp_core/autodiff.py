"""Pure-JAX & Equinox damped fixed-point IFT solver with custom VJP and XLA recompilation benchmarks."""

from __future__ import annotations

import functools
import time
from collections.abc import Callable, Sequence
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp


def _contraction_step(z: jax.Array, theta: jax.Array, w_mat: jax.Array, x: jax.Array) -> jax.Array:
    """Real-analytic contraction map ``f(z; theta, W, x) = theta[0] * tanh(W @ z + x) + theta[1]``."""
    return theta[0] * jnp.tanh(w_mat @ z + x) + theta[1]


def solve_fixed_point_ift(
    theta: jax.Array,
    w_mat: jax.Array,
    x: jax.Array,
    *,
    damping: float = 0.6,
    tol: float = 1e-13,
    max_iter: int = 500,
) -> jax.Array:
    """Solve ``z* = theta[0] * tanh(W z* + x) + theta[1]`` via damped iteration with custom IFT VJP.

    Forward pass uses an O(1)-memory ``lax.while_loop``. Backward pass solves the adjoint
    linear system ``(I - J_z^T) v = g`` matrix-free via ``jax.vjp`` fixed-point iteration
    (Blondel et al., 2022) and pulls ``v`` back through ``(theta, W, x)``.
    """
    return _solve_fp_custom(theta, w_mat, x, float(damping), float(tol), int(max_iter))


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5))
def _solve_fp_custom(
    theta: jax.Array,
    w_mat: jax.Array,
    x: jax.Array,
    damping: float,
    tol: float,
    max_iter: int,
) -> jax.Array:
    return _solve_fp_forward(theta, w_mat, x, damping, tol, max_iter)[0]


def _solve_fp_forward(
    theta: jax.Array,
    w_mat: jax.Array,
    x: jax.Array,
    damping: float,
    tol: float,
    max_iter: int,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
    z_dtype = jnp.result_type(theta, w_mat, x)
    r_dtype = jnp.finfo(z_dtype).dtype
    z0 = jnp.zeros(x.shape, dtype=z_dtype)
    lam = jnp.asarray(damping, dtype=r_dtype)

    def _cond(state: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        _, diff, it = state
        return (diff > tol) & (it < max_iter)

    def _body(state: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
        z, _, it = state
        fz = _contraction_step(z, theta, w_mat, x)
        z_next = (1.0 - lam) * z + lam * fz
        diff = jnp.real(jnp.linalg.norm(z_next - z)).astype(r_dtype)
        return z_next, diff, it + 1

    z_star, _, _ = jax.lax.while_loop(_cond, _body, (z0, jnp.asarray(jnp.inf, dtype=r_dtype), jnp.asarray(0)))
    return z_star, (z_star, theta, w_mat, x)


def _solve_fp_bwd(
    damping: float,
    tol: float,
    max_iter: int,
    residuals: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    g: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    z_star, theta, w_mat, x = residuals
    _, vjp_z = jax.vjp(lambda z: _contraction_step(z, theta, w_mat, x), z_star)
    lam = jnp.asarray(damping, dtype=z_star.dtype)

    def _cond(state: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        _, diff, it = state
        return (diff > tol) & (it < max_iter)

    def _body(state: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
        v, _, it = state
        tv = vjp_z(v)[0]
        v_next = (1.0 - lam) * v + lam * (g + tv)
        diff = jnp.linalg.norm(v_next - v)
        return v_next, diff, it + 1

    v_star, _, _ = jax.lax.while_loop(_cond, _body, (g, jnp.asarray(jnp.inf, dtype=g.dtype), jnp.asarray(0)))
    _, vjp_params = jax.vjp(lambda th, w, inp: _contraction_step(z_star, th, w, inp), theta, w_mat, x)
    return vjp_params(v_star)


_solve_fp_custom.defvjp(_solve_fp_forward, _solve_fp_bwd)


def solve_fixed_point_unrolled(
    theta: jax.Array,
    w_mat: jax.Array,
    x: jax.Array,
    *,
    damping: float = 0.6,
    n_iters: int = 60,
) -> jax.Array:
    """Unrolled ``lax.scan`` fixed-point solver (stores all ``n_iters`` intermediate activations)."""
    lam = jnp.asarray(damping, dtype=x.dtype)

    def _body(z: jax.Array, _: None) -> tuple[jax.Array, None]:
        z_next = (1.0 - lam) * z + lam * _contraction_step(z, theta, w_mat, x)
        return z_next, None

    z_star, _ = jax.lax.scan(_body, jnp.zeros_like(x), xs=None, length=n_iters)
    return z_star


class DampedFixedPointSolver(eqx.Module):
    """Reusable Equinox module wrapping the custom-VJP damped fixed-point IFT solver."""

    w_mat: jax.Array
    damping: float = eqx.field(static=True)
    tol: float = eqx.field(static=True)
    max_iter: int = eqx.field(static=True)

    def __init__(
        self,
        dim: int,
        key: jax.Array,
        *,
        spectral_scale: float = 0.5,
        damping: float = 0.6,
        tol: float = 1e-13,
        max_iter: int = 500,
    ) -> None:
        dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
        raw = jax.random.normal(key, (dim, dim), dtype=dtype)
        # Scale by spectral norm so the map is strictly contractive.
        s_max = jnp.linalg.norm(raw, ord=2)
        self.w_mat = (spectral_scale / jnp.maximum(s_max, 1e-12)) * raw
        self.damping = float(damping)
        self.tol = float(tol)
        self.max_iter = int(max_iter)

    def __call__(self, theta: jax.Array, x: jax.Array) -> jax.Array:
        return solve_fixed_point_ift(
            theta, self.w_mat, x, damping=self.damping, tol=self.tol, max_iter=self.max_iter
        )


def count_jit_compilations(fn: Callable[[jax.Array], jax.Array], inputs: Sequence[jax.Array]) -> int:
    """Count how many times ``jax.jit(fn)`` traces/compiles across ``inputs``."""
    trace_count = 0

    def _wrapped(z: jax.Array) -> jax.Array:
        nonlocal trace_count
        trace_count += 1
        return fn(z)

    jitted = jax.jit(_wrapped)
    for inp in inputs:
        out = jitted(inp)
        jax.block_until_ready(out)
    return trace_count


def benchmark_unrolled_vs_ift(
    *,
    dim: int = 16,
    n_iters: int = 60,
    damping: float = 0.7,
) -> dict[str, Any]:
    """Compare unrolled ``lax.scan`` vs. custom-VJP IFT solver on accuracy, iteration count, and latency."""
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    solver = DampedFixedPointSolver(dim, jax.random.key(7), spectral_scale=0.6, damping=damping, tol=1e-13)
    theta = jnp.asarray([0.75, 0.15], dtype=dtype)
    x = jnp.linspace(-0.5, 0.5, dim, dtype=dtype)

    def _loss_ift(th: jax.Array) -> jax.Array:
        z = solver(th, x)
        return 0.5 * jnp.sum(z * z)

    def _loss_unroll(th: jax.Array) -> jax.Array:
        z = solve_fixed_point_unrolled(th, solver.w_mat, x, damping=damping, n_iters=n_iters)
        return 0.5 * jnp.sum(z * z)

    g_ift_fn = jax.jit(jax.grad(_loss_ift))
    g_unr_fn = jax.jit(jax.grad(_loss_unroll))
    # Warm up XLA compilation
    g_ift = g_ift_fn(theta)
    g_unr = g_unr_fn(theta)
    jax.block_until_ready((g_ift, g_unr))

    t0 = time.perf_counter()
    for _ in range(25):
        jax.block_until_ready(g_ift_fn(theta))
    ift_ms = (time.perf_counter() - t0) * 1000.0 / 25.0

    t1 = time.perf_counter()
    for _ in range(25):
        jax.block_until_ready(g_unr_fn(theta))
    unr_ms = (time.perf_counter() - t1) * 1000.0 / 25.0

    # Track convergence trace for plotting
    z_curr = jnp.zeros_like(x)
    lam = jnp.asarray(damping, dtype=dtype)
    residuals = []
    for _ in range(40):
        z_next = (1.0 - lam) * z_curr + lam * _contraction_step(z_curr, theta, solver.w_mat, x)
        residuals.append(float(jnp.linalg.norm(z_next - z_curr)))
        z_curr = z_next

    return {
        "grad_ift": g_ift,
        "grad_unrolled": g_unr,
        "max_grad_diff": float(jnp.max(jnp.abs(g_ift - g_unr))),
        "ift_ms": ift_ms,
        "unrolled_ms": unr_ms,
        "residuals": residuals,
        "dim": dim,
        "n_iters": n_iters,
    }
