"""Pure-JAX float64 stochastic generators: alpha-stable (Nolan S^0), fGn, and LFSM increments."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import jax.random as jr


def sample_alpha_stable(
    key: jax.Array,
    shape: tuple[int, ...],
    alpha: float | jax.Array,
    beta: float | jax.Array = 0.0,
    scale: float | jax.Array = 1.0,
    loc: float | jax.Array = 0.0,
) -> jax.Array:
    """Sample univariate alpha-stable variates in **Nolan's S^0 parameterisation**.

    Uses Chambers–Mallows–Stuck (1976) transformed to Nolan's S^0 convention, which
    is jointly continuous across ``alpha = 1`` (avoiding the S^1 tan(pi*alpha/2) pole
    that breaks AD and MCMC; see ADR-0003 and Nolan 2020).

    Note:
        At ``alpha = 2, scale = 1, loc = 0``, variance is ``2 * scale**2 = 2``
        (i.e. ``N(0, 2)``), matching the characteristic function
        ``exp(-scale**2 * |t|**2)``.

    Args:
        key: Typed JAX PRNG key (``jax.random.key``).
        shape: Output array shape.
        alpha: Stability index in ``(0, 2]``.
        beta: Skewness in ``[-1, 1]``.
        scale: Positive scale parameter ``gamma > 0``.
        loc: Location parameter ``delta``.
    """
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    alpha_arr = jnp.asarray(alpha, dtype=dtype)
    beta_arr = jnp.asarray(beta, dtype=dtype)
    scale_arr = jnp.asarray(scale, dtype=dtype)
    loc_arr = jnp.asarray(loc, dtype=dtype)

    k_u, k_w = jr.split(key, 2)
    eps = jnp.asarray(1e-12 if dtype == jnp.float64 else 1e-6, dtype=dtype)
    half_pi = jnp.asarray(0.5 * math.pi, dtype=dtype)

    u = jr.uniform(k_u, shape=shape, dtype=dtype, minval=-half_pi + eps, maxval=half_pi - eps)
    w = jnp.maximum(jr.exponential(k_w, shape=shape, dtype=dtype), eps)

    # Double-where guard prevents NaN gradients from the inactive branch at alpha == 1.
    is_one = jnp.abs(alpha_arr - 1.0) < jnp.asarray(1e-7, dtype=dtype)
    a_safe = jnp.where(is_one, jnp.asarray(1.5, dtype=dtype), alpha_arr)

    zeta = beta_arr * jnp.tan(half_pi * a_safe)
    b_val = jnp.arctan(zeta) / a_safe
    s_val = jnp.power(1.0 + zeta * zeta, 0.5 / a_safe)

    cos_u = jnp.maximum(jnp.cos(u), eps)
    term_cos = jnp.maximum(jnp.cos(u - a_safe * (u + b_val)), eps)
    x_s1 = (
        s_val
        * jnp.sin(a_safe * (u + b_val))
        / jnp.power(cos_u, 1.0 / a_safe)
        * jnp.power(term_cos / w, (1.0 - a_safe) / a_safe)
    )
    x_s0_neq1 = x_s1 - zeta

    # Exact alpha == 1 S^0 formula (Nolan 2020, Ch. 1).
    denom = jnp.maximum(half_pi + beta_arr * u, eps)
    x_s0_eq1 = (2.0 / math.pi) * (
        (half_pi + beta_arr * u) * jnp.tan(u)
        - beta_arr * jnp.log(jnp.maximum((half_pi * w * cos_u) / denom, eps))
    )

    x_std = jnp.where(is_one, x_s0_eq1, x_s0_neq1)
    return scale_arr * x_std + loc_arr


def fgn_autocovariance(lags: jax.Array, hurst: float | jax.Array) -> jax.Array:
    """Exact fractional Gaussian noise (fGn) autocovariance ``gamma(k)``."""
    h = jnp.asarray(hurst, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
    k = jnp.abs(jnp.asarray(lags, dtype=h.dtype))
    two_h = 2.0 * h
    return 0.5 * (jnp.power(k + 1.0, two_h) - 2.0 * jnp.power(k, two_h) + jnp.power(jnp.abs(k - 1.0), two_h))


def sample_fgn_davies_harte(
    key: jax.Array,
    n: int,
    hurst: float | jax.Array,
) -> jax.Array:
    """Generate exact unit-variance fGn of length ``n`` via Davies–Harte circulant embedding.

    Args:
        key: Typed JAX PRNG key.
        n: Series length (positive integer; powers of 2 are fastest for FFT).
        hurst: Hurst exponent ``H in (0, 1)``.
    """
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    m = 2 * n
    lags = jnp.arange(n, dtype=dtype)
    gamma = fgn_autocovariance(lags, hurst)
    row = jnp.concatenate([gamma, jnp.zeros((1,), dtype=dtype), gamma[1:][::-1]])
    lam = jnp.maximum(jnp.real(jnp.fft.fft(row)), 0.0)

    k0, k1, k2, k3 = jr.split(key, 4)
    z0 = jr.normal(k0, shape=(1,), dtype=dtype)
    zn = jr.normal(k1, shape=(1,), dtype=dtype)
    re = jr.normal(k2, shape=(n - 1,), dtype=dtype) / math.sqrt(2.0)
    im = jr.normal(k3, shape=(n - 1,), dtype=dtype) / math.sqrt(2.0)
    z_pos = re + 1j * im
    z_neg = jnp.conj(z_pos[::-1])
    z = jnp.concatenate([z0.astype(jnp.complex128 if dtype == jnp.float64 else jnp.complex64), z_pos, zn.astype(jnp.complex128 if dtype == jnp.float64 else jnp.complex64), z_neg])

    spectrum = jnp.sqrt(lam / float(m)) * z
    return jnp.real(jnp.fft.fft(spectrum))[:n]


def sample_lfsn_fft(
    key: jax.Array,
    n: int,
    hurst: float | jax.Array,
    alpha: float | jax.Array,
    *,
    mesh: int = 4,
    trunc: int = 256,
) -> jax.Array:
    """Sample symmetric linear fractional stable noise (LFSM increments) via FFT.

    Implements a discrete Stoev–Taqqu (2004) moving-average kernel approximation to
    ``X(t+1) - X(t) = int [(u)_+^d - (u-1)_+^d] dZ_alpha(t-u)`` with ``d = H - 1/alpha``,
    using a midpoint grid ``u_j = (j + 0.5) / mesh`` to avoid the ``0^d`` singularity
    when ``d < 0`` and switching cleanly to an indicator kernel at ``d = 0`` (exact
    i.i.d. symmetric alpha-stable increments).

    The discrete filter is unit-normalized in the ``ell^alpha`` norm so that the
    marginal scale parameter equals ``1.0`` across the entire ``(H, alpha)`` grid.
    """
    if n < 2 or mesh < 1 or trunc < 4:
        raise ValueError("Require n >= 2, mesh >= 1, and trunc >= 4.")
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    h_arr = jnp.asarray(hurst, dtype=dtype)
    a_arr = jnp.asarray(alpha, dtype=dtype)
    d = h_arr - 1.0 / a_arr

    k_len = mesh * trunc
    raw_fft_len = n * mesh + k_len
    fft_len = 1 << (raw_fft_len - 1).bit_length()

    u = (jnp.arange(k_len, dtype=dtype) + 0.5) / float(mesh)
    is_zero_d = jnp.abs(d) < jnp.asarray(1e-12, dtype=dtype)
    d_safe = jnp.where(is_zero_d, jnp.asarray(0.1, dtype=dtype), d)

    u_minus_1 = jnp.maximum(u - 1.0, 0.0)
    # Guard u_minus_1 == 0 when d_safe < 0 so gradients stay finite.
    pos_mask = u > 1.0
    u_m1_safe = jnp.where(pos_mask, u_minus_1, jnp.asarray(1.0, dtype=dtype))
    term2 = jnp.where(pos_mask, jnp.power(u_m1_safe, d_safe), jnp.asarray(0.0, dtype=dtype))
    kernel_frac = jnp.power(u, d_safe) - term2
    kernel_iid = jnp.where(u < 1.0, jnp.asarray(1.0, dtype=dtype), jnp.asarray(0.0, dtype=dtype))
    kernel = jnp.where(is_zero_d, kernel_iid, kernel_frac)

    # Normalize discrete kernel in ell^alpha so marginal S^0 scale == 1.
    norm_alpha = jnp.power(jnp.sum(jnp.power(jnp.abs(kernel) + 1e-30, a_arr)), 1.0 / a_arr)
    kernel = kernel / jnp.maximum(norm_alpha, jnp.asarray(1e-30, dtype=dtype))

    z = sample_alpha_stable(key, (fft_len,), alpha=a_arr, beta=0.0, scale=1.0, loc=0.0)
    conv = jnp.fft.irfft(jnp.fft.rfft(z) * jnp.fft.rfft(kernel, n=fft_len), n=fft_len)
    start = k_len
    return conv[start : start + n * mesh : mesh]


def sample_fbm_davies_harte(
    key: jax.Array,
    n: int,
    hurst: float | jax.Array,
) -> jax.Array:
    """Sample anchored fractional Brownian motion ``B_H(0)=0, ..., B_H(n-1)`` via Davies–Harte."""
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    fgn = sample_fgn_davies_harte(key, n - 1, hurst) if n > 2 else sample_fgn_davies_harte(key, 2, hurst)[:1]
    zero = jnp.zeros((1,), dtype=fgn.dtype)
    return jnp.concatenate([zero, jnp.cumsum(fgn)], axis=0)


def sample_lfsm_fft(
    key: jax.Array,
    n: int,
    hurst: float | jax.Array,
    alpha: float | jax.Array,
    *,
    mesh: int = 4,
    trunc: int = 256,
) -> jax.Array:
    """Sample anchored linear fractional stable motion ``L_{H,alpha}(0)=0, ..., L_{H,alpha}(n-1)``."""
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    inc = sample_lfsn_fft(key, n - 1, hurst, alpha, mesh=mesh, trunc=trunc) if n > 2 else sample_lfsn_fft(key, 2, hurst, alpha, mesh=mesh, trunc=trunc)[:1]
    zero = jnp.zeros((1,), dtype=inc.dtype)
    return jnp.concatenate([zero, jnp.cumsum(inc)], axis=0)


def empirical_characteristic_function(samples: jax.Array, t_grid: jax.Array) -> jax.Array:
    """Compute the empirical characteristic function ``mean_i exp(i * t * X_i)`` on ``t_grid``."""
    x_arr = jnp.asarray(samples, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
    t_arr = jnp.asarray(t_grid, dtype=x_arr.dtype)
    return jnp.mean(jnp.exp(1j * t_arr[:, None] * x_arr[None, :]), axis=1)


def ecf_stable_gof(
    samples: jax.Array,
    alpha: float | jax.Array,
    beta: float | jax.Array = 0.0,
    scale: float | jax.Array = 1.0,
    loc: float | jax.Array = 0.0,
    *,
    t_grid: jax.Array | None = None,
    tol: float = 0.04,
) -> dict[str, jax.Array]:
    """Goodness-of-fit comparison between empirical CF and exact Nolan S^0 theoretical CF."""
    from dpp_core.measure_lp import stable_characteristic_function

    grid = jnp.linspace(0.1, 2.0, 20, dtype=jnp.float64) if t_grid is None else jnp.asarray(t_grid, dtype=jnp.float64)
    ecf = empirical_characteristic_function(samples, grid)
    cf_theo = stable_characteristic_function(grid, alpha=alpha, beta=beta, scale=scale, loc=loc)
    diff = jnp.abs(ecf - cf_theo)
    max_diff = jnp.max(diff)
    rmse = jnp.sqrt(jnp.mean(diff * diff))
    return {
        "t_grid": grid,
        "ecf": ecf,
        "cf_theo": cf_theo,
        "max_abs_diff": max_diff,
        "rmse": rmse,
        "passed": max_diff < tol,
    }


def empirical_codifference(
    x: jax.Array,
    *,
    max_lag: int = 16,
    theta: float = 1.0,
    eps: float = 1e-12,
) -> jax.Array:
    """Estimate sample codifference ``tau(k; theta)`` for lags ``k = 0..max_lag``.

    Always well-defined for all ``alpha in (0, 2]`` (unlike autocovariance when ``alpha < 2``),
    and reduces identically to ``theta^2 * Cov(X_t, X_{t+k})`` at ``alpha = 2``.
    """
    x_arr = jnp.asarray(x, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
    th = jnp.asarray(theta, dtype=x_arr.dtype)
    eps_arr = jnp.asarray(eps, dtype=x_arr.dtype)
    n = int(x_arr.shape[0])
    vals = []
    for k in range(max_lag + 1):
        a = x_arr[: n - k] if k > 0 else x_arr
        b = x_arr[k:] if k > 0 else x_arr
        phi_diff = jnp.maximum(jnp.abs(jnp.mean(jnp.exp(1j * th * (a - b)))), eps_arr)
        phi_a = jnp.maximum(jnp.abs(jnp.mean(jnp.exp(1j * th * a))), eps_arr)
        phi_b = jnp.maximum(jnp.abs(jnp.mean(jnp.exp(-1j * th * b))), eps_arr)
        vals.append(jnp.log(phi_diff) - jnp.log(phi_a) - jnp.log(phi_b))
    return jnp.stack(vals)


def flom_dispersion_curve(
    x: jax.Array,
    p_values: jax.Array,
    *,
    sample_sizes: tuple[int, ...] = (256, 1024, 4096, 16384),
) -> jax.Array:
    """Compute empirical FLOM magnitudes ``(mean |X|^p)^{1/p}`` across prefix sample sizes."""
    x_arr = jnp.abs(jnp.asarray(x, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32))
    p_arr = jnp.asarray(p_values, dtype=x_arr.dtype)
    cols = []
    for n in sample_sizes:
        prefix = x_arr[:n]
        cols.append(jnp.power(jnp.mean(jnp.power(jnp.maximum(prefix[None, :], 1e-300), p_arr[:, None]), axis=1), 1.0 / p_arr))
    return jnp.stack(cols, axis=1)

