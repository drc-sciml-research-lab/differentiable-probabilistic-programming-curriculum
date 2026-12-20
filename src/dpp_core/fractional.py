"""Fractional calculus operators (Mittag-Leffler, RL, Caputo graded-L1, GL FFT custom VJP) for M7."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


def _work_dtype() -> jnp.dtype[Any]:
    return jnp.float64 if jax.config.jax_enable_x64 else jnp.float32


def mittag_leffler(
    z: jax.Array | float,
    beta: float = 0.5,
    gamma: float = 1.0,
    *,
    n_terms: int = 100,
) -> jax.Array:
    """Evaluate the two-parameter Mittag-Leffler function E_{beta, gamma}(z) in float64.

    Uses ``E_{beta, gamma}(z) = sum_{k=0}^{n_terms-1} z^k / Gamma(beta*k + gamma)``.
    Accurate to ~1e-14 on moderate |z| (e.g., |z| <= 3 for beta >= 0.5, or beta=1 up to |z|=10).
    Note: large negative arguments require Garrappa's contour-integral inversion to avoid cancellation.
    """
    dtype = _work_dtype()
    z_arr = jnp.asarray(z, dtype=dtype)
    beta_arr = jnp.asarray(beta, dtype=dtype)
    gamma_arr = jnp.asarray(gamma, dtype=dtype)
    ks = jnp.arange(n_terms, dtype=dtype)

    def _term(k: jax.Array) -> jax.Array:
        log_denom = jax.lax.lgamma(beta_arr * k + gamma_arr)
        is_zero = z_arr == 0.0
        safe_abs = jnp.where(is_zero, jnp.ones_like(z_arr), jnp.abs(z_arr))
        log_mag = k * jnp.log(safe_abs) - log_denom
        sign = jnp.where((z_arr < 0.0) & ((k.astype(jnp.int64) % 2) == 1), -1.0, 1.0)
        val = sign * jnp.exp(log_mag)
        return jnp.where(is_zero, jnp.where(k == 0.0, jnp.exp(-log_denom), 0.0), val)

    terms = jax.vmap(_term)(ks)
    return jnp.sum(terms, axis=0)


def _gl_weights_and_dbeta(beta: jax.Array, n: int) -> tuple[jax.Array, jax.Array]:
    """Compute Grünwald-Letnikov binomial weights w_k and exact derivatives dw_k/dbeta in O(n)."""
    dtype = beta.dtype
    if n <= 1:
        return jnp.ones((n,), dtype=dtype), jnp.zeros((n,), dtype=dtype)

    ks = jnp.arange(1, n, dtype=dtype)

    def _step(carry: tuple[jax.Array, jax.Array], k: jax.Array) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
        w_prev, dw_prev = carry
        factor = 1.0 - (beta + 1.0) / k
        w_next = w_prev * factor
        dw_next = dw_prev * factor - w_prev / k
        return (w_next, dw_next), (w_next, dw_next)

    _, (w_tail, dw_tail) = jax.lax.scan(_step, (jnp.asarray(1.0, dtype=dtype), jnp.asarray(0.0, dtype=dtype)), ks)
    w = jnp.concatenate([jnp.ones((1,), dtype=dtype), w_tail])
    dw = jnp.concatenate([jnp.zeros((1,), dtype=dtype), dw_tail])
    return w, dw


def gl_weights(beta: jax.Array | float, n: int) -> jax.Array:
    """Return length-``n`` Grünwald-Letnikov weights ``w_0=1, w_k = w_{k-1} * (1 - (beta+1)/k)``."""
    b_arr = jnp.asarray(beta, dtype=_work_dtype())
    w, _ = _gl_weights_and_dbeta(b_arr, n)
    return w


def gl_fractional_deriv_direct(y: jax.Array, beta: jax.Array | float, dt: float) -> jax.Array:
    """Reference O(N^2) lower-triangular Toeplitz Grünwald-Letnikov derivative of order ``beta``."""
    dtype = _work_dtype()
    y_arr = jnp.asarray(y, dtype=dtype)
    b_arr = jnp.asarray(beta, dtype=dtype)
    dt_arr = jnp.asarray(dt, dtype=dtype)
    n = int(y_arr.shape[0])
    w = gl_weights(b_arr, n)
    idx = jnp.arange(n)
    diff = idx[:, None] - idx[None, :]
    toeplitz = jnp.where(diff >= 0, w[jnp.clip(diff, 0, n - 1)], jnp.zeros((), dtype=dtype))
    return (dt_arr ** (-b_arr)) * (toeplitz @ y_arr)


def _fft_causal_conv(w: jax.Array, x: jax.Array) -> jax.Array:
    """Causal linear convolution of two length-N arrays truncated to length N in O(N log N)."""
    n = int(w.shape[0])
    m = 1 << max(1, (2 * n - 1).bit_length())
    conv = jnp.fft.irfft(jnp.fft.rfft(w, n=m) * jnp.fft.rfft(x, n=m), n=m)
    return conv[:n]


@functools.partial(jax.custom_vjp, nondiff_argnums=(2,))
def gl_fractional_deriv_fft(y: jax.Array, beta: jax.Array | float, dt: float) -> jax.Array:
    """O(N log N) causal Toeplitz-FFT Grünwald-Letnikov derivative with custom reverse-correlation VJP."""
    dtype = _work_dtype()
    y_arr = jnp.asarray(y, dtype=dtype)
    b_arr = jnp.asarray(beta, dtype=dtype)
    w, _ = _gl_weights_and_dbeta(b_arr, int(y_arr.shape[0]))
    return (jnp.asarray(dt, dtype=dtype) ** (-b_arr)) * _fft_causal_conv(w, y_arr)


def _gl_fft_fwd(y: jax.Array, beta: jax.Array | float, dt: float) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]:
    dtype = _work_dtype()
    y_arr = jnp.asarray(y, dtype=dtype)
    b_arr = jnp.asarray(beta, dtype=dtype)
    dt_arr = jnp.asarray(dt, dtype=dtype)
    w, dw = _gl_weights_and_dbeta(b_arr, int(y_arr.shape[0]))
    out = (dt_arr ** (-b_arr)) * _fft_causal_conv(w, y_arr)
    return out, (y_arr, b_arr, w, dw, out)


def _gl_fft_bwd(
    dt: float,
    res: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    g: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    y_arr, b_arr, w, dw, out = res
    dt_arr = jnp.asarray(dt, dtype=y_arr.dtype)
    scale = dt_arr ** (-b_arr)
    # Transpose of lower-triangular Toeplitz is reverse causal correlation.
    y_bar = scale * _fft_causal_conv(w, g[::-1])[::-1]
    dconv_dbeta = _fft_causal_conv(dw, y_arr)
    beta_bar = jnp.sum(g * (-jnp.log(dt_arr) * out + scale * dconv_dbeta))
    return y_bar, beta_bar


gl_fractional_deriv_fft.defvjp(_gl_fft_fwd, _gl_fft_bwd)


def rl_fractional_integral(y: jax.Array, beta: float, dt: float) -> jax.Array:
    """Riemann-Liouville fractional integral of order ``beta > 0`` via negative-order GL weights."""
    if beta <= 0.0:
        raise ValueError(f"beta must be > 0 for fractional integral, got {beta}")
    dtype = _work_dtype()
    y_arr = jnp.asarray(y, dtype=dtype)
    b_arr = jnp.asarray(-beta, dtype=dtype)
    w, _ = _gl_weights_and_dbeta(b_arr, int(y_arr.shape[0]))
    return (jnp.asarray(dt, dtype=dtype) ** beta) * _fft_causal_conv(w, y_arr)


def make_graded_mesh(n_steps: int, t1: float = 1.0, r: float = 1.0) -> jax.Array:
    """Construct Stynes graded mesh ``t_j = t1 * (j / N)^r`` for ``j = 0, ..., N``."""
    dtype = _work_dtype()
    j = jnp.arange(n_steps + 1, dtype=dtype)
    return jnp.asarray(t1, dtype=dtype) * ((j / float(n_steps)) ** r)


def caputo_l1_solve(
    beta: float,
    lam: float,
    u0: float | jax.Array,
    rhs_fn: Callable[[jax.Array], jax.Array],
    ts: jax.Array,
) -> jax.Array:
    """Solve linear Caputo FDE ``^C D_t^beta u(t) + lam * u(t) = rhs_fn(t)`` via graded L1 scheme."""
    if not (0.0 < beta <= 1.0):
        raise ValueError(f"Fractional order beta must lie in (0, 1], got {beta}")
    dtype = _work_dtype()
    ts_arr = jnp.asarray(ts, dtype=dtype)
    n_steps = int(ts_arr.shape[0]) - 1
    b_arr = jnp.asarray(beta, dtype=dtype)
    lam_arr = jnp.asarray(lam, dtype=dtype)
    rhs = jnp.asarray(rhs_fn(ts_arr), dtype=dtype)
    gamma_2mb = jnp.exp(jax.lax.lgamma(2.0 - b_arr))
    inv_g = 1.0 / gamma_2mb

    u = jnp.zeros((n_steps + 1,), dtype=dtype).at[0].set(jnp.asarray(u0, dtype=dtype))
    dts = ts_arr[1:] - ts_arr[:-1]
    t_left = ts_arr[:-1]
    t_right = ts_arr[1:]
    idx = jnp.arange(n_steps)

    def _step(n: int, u_curr: jax.Array) -> jax.Array:
        tn = ts_arr[n]
        # Only indices j < n enter the causal sum; guard powers against negative differences.
        diff_l = jnp.maximum(tn - t_left, 0.0)
        diff_r = jnp.maximum(tn - t_right, 0.0)
        d_nj = (diff_l ** (1.0 - b_arr) - diff_r ** (1.0 - b_arr)) / dts
        du = u_curr[1:] - u_curr[:-1]
        hist_mask = idx < (n - 1)
        hist = jnp.sum(jnp.where(hist_mask, d_nj * du, 0.0))
        d_diag = dts[n - 1] ** (-b_arr)
        num = rhs[n] + inv_g * (d_diag * u_curr[n - 1] - hist)
        den = inv_g * d_diag + lam_arr
        return u_curr.at[n].set(num / den)

    return jax.lax.fori_loop(1, n_steps + 1, _step, u)


def measure_caputo_l1_orders(
    beta: float = 0.5,
    lam: float = 1.0,
    ns: tuple[int, ...] = (32, 64, 128, 256),
    *,
    t1: float = 1.0,
) -> dict[str, Any]:
    """Compare uniform (r=1) vs. Stynes optimal graded (r=(2-beta)/beta) Caputo L1 convergence."""
    dtype = _work_dtype()
    r_opt = (2.0 - beta) / beta
    g_1pb = float(jnp.exp(jax.lax.lgamma(jnp.asarray(1.0 + beta, dtype=dtype))))
    g_3mb = float(jnp.exp(jax.lax.lgamma(jnp.asarray(3.0 - beta, dtype=dtype))))

    def _exact(t: jax.Array) -> jax.Array:
        return (t ** beta) + (t ** 2)

    def _rhs(t: jax.Array) -> jax.Array:
        return g_1pb + (2.0 / g_3mb) * (t ** (2.0 - beta)) + lam * _exact(t)

    errs_u: list[float] = []
    errs_g: list[float] = []
    for n in ns:
        ts_u = make_graded_mesh(n, t1=t1, r=1.0)
        u_u = caputo_l1_solve(beta, lam, 0.0, _rhs, ts_u)
        errs_u.append(float(jnp.max(jnp.abs(u_u - _exact(ts_u)))))

        ts_g = make_graded_mesh(n, t1=t1, r=r_opt)
        u_g = caputo_l1_solve(beta, lam, 0.0, _rhs, ts_g)
        errs_g.append(float(jnp.max(jnp.abs(u_g - _exact(ts_g)))))

    log_inv_n = np.log(np.asarray(ns, dtype=np.float64))
    order_u = float(-np.polyfit(log_inv_n, np.log(errs_u), 1)[0])
    order_g = float(-np.polyfit(log_inv_n, np.log(errs_g), 1)[0])
    return {
        "beta": beta,
        "r_opt": r_opt,
        "ns": np.asarray(ns, dtype=np.int64),
        "errors_uniform": np.asarray(errs_u, dtype=np.float64),
        "errors_graded": np.asarray(errs_g, dtype=np.float64),
        "order_uniform": order_u,
        "order_graded": order_g,
        "expected_uniform": beta,
        "expected_graded": 2.0 - beta,
    }
