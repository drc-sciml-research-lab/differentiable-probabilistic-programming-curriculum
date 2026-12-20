"""Pure-JAX float64 measure-theoretic, L^p, characteristic-function inversion, and tail-index utilities."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np


def _panel_gauss_legendre(t_max: float, n_quad: int, order: int = 32) -> tuple[jax.Array, jax.Array]:
    """Return strictly positive Gauss-Legendre nodes and weights on ``(0, t_max)``."""
    n_panels = max(1, int(n_quad) // order)
    nodes_ref, weights_ref = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(0.0, float(t_max), n_panels + 1, dtype=np.float64)
    a = edges[:-1, None]
    b = edges[1:, None]
    nodes = (0.5 * (b - a) * nodes_ref[None, :] + 0.5 * (b + a)).reshape(-1)
    weights = (0.5 * (b - a) * weights_ref[None, :]).reshape(-1)
    return jnp.asarray(nodes, dtype=jnp.float64), jnp.asarray(weights, dtype=jnp.float64)


def require_float64(x: jax.Array | None = None, *, name: str = "input") -> None:
    """Enforce ADR-0003 float64 precision policy for CF inversion and convergence checks."""
    if not jax.config.jax_enable_x64:
        raise ValueError(
            "float64 is disabled (JAX_ENABLE_X64=0). Enable x64 with "
            "`jax.config.update('jax_enable_x64', True)` before running CF inversion."
        )
    if x is not None and x.dtype not in (jnp.float64, jnp.complex128):
        raise ValueError(f"Expected {name} to have float64/complex128 dtype, got {x.dtype}.")


def stable_characteristic_function(
    t: jax.Array,
    alpha: float | jax.Array,
    beta: float | jax.Array = 0.0,
    scale: float | jax.Array = 1.0,
    loc: float | jax.Array = 0.0,
) -> jax.Array:
    """Exact Nolan S^0 characteristic function ``E[exp(i t X)]`` for alpha-stable laws.

    Jointly continuous across ``alpha = 1`` with double-where masking so JAX reverse-
    and forward-mode gradients with respect to ``(alpha, beta, scale, loc)`` stay finite.
    Note: at ``alpha = 2, scale = 1, loc = 0``, ``phi(t) = exp(-t^2)`` (i.e. ``N(0, 2)``).
    """
    require_float64()
    t_arr = jnp.asarray(t, dtype=jnp.float64)
    a_arr = jnp.asarray(alpha, dtype=jnp.float64)
    b_arr = jnp.asarray(beta, dtype=jnp.float64)
    g_arr = jnp.asarray(scale, dtype=jnp.float64)
    d_arr = jnp.asarray(loc, dtype=jnp.float64)

    abs_t = jnp.abs(t_arr)
    sgn_t = jnp.sign(t_arr)
    is_zero_t = abs_t < 1e-30
    abs_t_safe = jnp.where(is_zero_t, 1.0, abs_t)
    gt_safe = g_arr * abs_t_safe

    # Double-where guard on alpha == 1 prevents 0 * inf/NaN gradient leak.
    is_one = jnp.abs(a_arr - 1.0) < 1e-7
    a_safe = jnp.where(is_one, 1.5, a_arr)

    half_pi = 0.5 * math.pi
    tan_term = jnp.tan(half_pi * a_safe)
    # Nolan (2020) S^0: 1 + i * beta * sign(t) * tan(pi*alpha/2) * (|gamma*t|^(1-alpha) - 1)
    factor_neq1 = 1.0 + 1j * b_arr * sgn_t * tan_term * (jnp.power(gt_safe, 1.0 - a_safe) - 1.0)
    log_phi_neq1 = -jnp.power(gt_safe, a_safe) * factor_neq1 + 1j * d_arr * t_arr

    # Exact alpha == 1 limit (note: lim_{a->1} tan(pi*a/2)*((gt)^(1-a) - 1) = (2/pi)*log(gt))
    factor_eq1 = 1.0 + 1j * b_arr * (2.0 / math.pi) * sgn_t * jnp.log(gt_safe)
    log_phi_eq1 = -gt_safe * factor_eq1 + 1j * d_arr * t_arr

    log_phi = jnp.where(is_one, log_phi_eq1, log_phi_neq1)
    log_phi = jnp.where(is_zero_t, 0.0 + 0.0j, log_phi)
    return jnp.exp(log_phi)


def gil_pelaez_pdf(
    x: jax.Array,
    alpha: float | jax.Array,
    beta: float | jax.Array = 0.0,
    scale: float | jax.Array = 1.0,
    loc: float | jax.Array = 0.0,
    *,
    t_max: float = 40.0,
    n_quad: int = 2048,
) -> jax.Array:
    """Invert a Nolan S^0 characteristic function to its PDF via midpoint quadrature.

    Computes ``f(x) = (1/pi) * int_0^{t_max} Re[exp(-i t x) phi(t)] dt`` in pure JAX float64.
    """
    x_arr = jnp.asarray(x)
    require_float64(x_arr, name="x")
    t_grid, weights = _panel_gauss_legendre(t_max, n_quad)
    phi = stable_characteristic_function(t_grid, alpha=alpha, beta=beta, scale=scale, loc=loc)

    x_flat = x_arr.reshape(-1)
    phases = jnp.exp(-1j * x_flat[:, None] * t_grid[None, :])
    integrand = jnp.real(phases * phi[None, :])
    pdf_flat = (1.0 / math.pi) * (integrand @ weights)
    return pdf_flat.reshape(x_arr.shape)


def gil_pelaez_cdf(
    x: jax.Array,
    alpha: float | jax.Array,
    beta: float | jax.Array = 0.0,
    scale: float | jax.Array = 1.0,
    loc: float | jax.Array = 0.0,
    *,
    t_max: float = 40.0,
    n_quad: int = 2048,
) -> jax.Array:
    """Compute CDF via Gil-Pelaez (1951) inversion in pure JAX float64.

    ``F(x) = 1/2 - (1/pi) * int_0^{t_max} Im[exp(-i t x) phi(t)] / t dt``.
    Midpoint nodes strictly avoid the removable ``t = 0`` singularity.
    """
    x_arr = jnp.asarray(x)
    require_float64(x_arr, name="x")
    t_grid, weights = _panel_gauss_legendre(t_max, n_quad)
    phi = stable_characteristic_function(t_grid, alpha=alpha, beta=beta, scale=scale, loc=loc)

    x_flat = x_arr.reshape(-1)
    phases = jnp.exp(-1j * x_flat[:, None] * t_grid[None, :])
    integrand = jnp.imag(phases * phi[None, :]) / t_grid[None, :]
    cdf_flat = 0.5 - (1.0 / math.pi) * (integrand @ weights)
    return cdf_flat.reshape(x_arr.shape)


def fft_cf_invert_pdf(
    alpha: float | jax.Array,
    beta: float | jax.Array = 0.0,
    scale: float | jax.Array = 1.0,
    loc: float | jax.Array = 0.0,
    *,
    n_grid: int = 4096,
    dx: float = 0.05,
) -> tuple[jax.Array, jax.Array]:
    """Invert Nolan S^0 CF onto a uniform spatial grid via centered float64 FFT.

    Uses ``x_j = (j - N/2) * dx`` and ``t_k = (k - N/2) * dt`` with ``dt = 2*pi / (N * dx)``
    so the Fourier inversion integral maps directly to a single ``jnp.fft.fft``.
    """
    require_float64()
    if n_grid < 16 or (n_grid & (n_grid - 1)) != 0:
        raise ValueError(f"n_grid must be a power of 2 >= 16, got {n_grid}")
    dt = (2.0 * math.pi) / (float(n_grid) * float(dx))
    j_idx = jnp.arange(n_grid, dtype=jnp.float64)
    x_grid = (j_idx - 0.5 * float(n_grid)) * float(dx)
    t_grid = (j_idx - 0.5 * float(n_grid)) * dt

    phi = stable_characteristic_function(t_grid, alpha=alpha, beta=beta, scale=scale, loc=loc)
    alt = jnp.where((j_idx.astype(jnp.int64) % 2) == 0, 1.0, -1.0)
    # Shift integrand so t=0 and x=0 stay centered without wraparound aliasing.
    raw = jnp.fft.fft(alt * phi)
    pdf_grid = (dt / (2.0 * math.pi)) * jnp.real(alt * raw)
    return x_grid, pdf_grid


def layer_cake_moment_curve(
    x_samples: jax.Array,
    p_values: jax.Array,
    *,
    sample_sizes: tuple[int, ...] = (256, 1024, 4096, 16384),
) -> jax.Array:
    """Estimate empirical p-th absolute moments ``E[|X|^p]`` across prefix sample sizes.

    Demonstrates the Tonelli / layer-cake convergence boundary:
      ``E[|X|^p] = p * int_0^infty t^{p-1} P(|X| > t) dt < inf  <==>  p < alpha``.
    Returns shape ``(len(p_values), len(sample_sizes))``.
    """
    x_arr = jnp.asarray(x_samples, dtype=jnp.float64)
    p_arr = jnp.asarray(p_values, dtype=jnp.float64)
    abs_x = jnp.abs(x_arr)
    cols = []
    n_total = int(abs_x.shape[0])
    for n in sample_sizes:
        if n > n_total:
            raise ValueError(f"Requested sample size {n} exceeds length {n_total}.")
        prefix = abs_x[:n]
        cols.append(jnp.mean(jnp.power(jnp.maximum(prefix[None, :], 1e-300), p_arr[:, None]), axis=1))
    return jnp.stack(cols, axis=1)


def estimate_ccdf_tail_slope(
    x_samples: jax.Array,
    *,
    q_low: float = 0.80,
    q_high: float = 0.985,
    n_bins: int = 24,
) -> dict[str, jax.Array]:
    """Estimate Pareto tail exponent ``alpha_hat`` from log-log CCDF slope of ``|X|``.

    For ``P(|X| > t) ~ C * t^{-alpha}``, ``log P(|X| > t)`` is linear in ``log t``
    with slope ``-alpha``.
    """
    abs_x = jnp.sort(jnp.abs(jnp.asarray(x_samples, dtype=jnp.float64)))
    n = abs_x.shape[0]
    t_lo = jnp.quantile(abs_x, q_low)
    t_hi = jnp.quantile(abs_x, q_high)
    ts = jnp.geomspace(jnp.maximum(t_lo, 1e-12), jnp.maximum(t_hi, t_lo + 1e-6), n_bins)
    ccdf = jnp.mean(abs_x[None, :] > ts[:, None], axis=1)
    ccdf = jnp.maximum(ccdf, 1.0 / float(n))
    lx = jnp.log(ts)
    ly = jnp.log(ccdf)
    xc = lx - jnp.mean(lx)
    slope = jnp.sum((ly - jnp.mean(ly)) * xc) / jnp.sum(xc * xc)
    return {"alpha_hat": -slope, "ts": ts, "ccdf": ccdf, "slope": slope}


def estimate_hill_tail_exponent(x_samples: jax.Array, *, k_fraction: float = 0.08) -> jax.Array:
    """Classic Hill (1975) tail-index estimator on the upper ``k`` order statistics of ``|X|``."""
    abs_x = jnp.sort(jnp.abs(jnp.asarray(x_samples, dtype=jnp.float64)))[::-1]
    k = max(10, int(abs_x.shape[0] * k_fraction))
    top = jnp.maximum(abs_x[:k], 1e-300)
    thresh = jnp.maximum(abs_x[k], 1e-300)
    return 1.0 / jnp.mean(jnp.log(top / thresh))
