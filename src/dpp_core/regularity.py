"""Pure-JAX float64 functional analysis, periodic DWT, Besov B^s_{p,q}, and Gagliardo W^{s,p} tools."""

from __future__ import annotations

import math

import jax
import jax.lax as lax
import jax.numpy as jnp

from dpp_core.estimators import db3_filters


def haar_filters(dtype: jnp.dtype = jnp.float64) -> tuple[jax.Array, jax.Array]:
    """Return orthonormal Haar decomposition ``(low, high)`` filters."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    lo = jnp.asarray([inv_sqrt2, inv_sqrt2], dtype=dtype)
    hi = jnp.asarray([-inv_sqrt2, inv_sqrt2], dtype=dtype)
    return lo, hi


def quasi_triangle_constant(p: float | jax.Array) -> jax.Array:
    """Return the exact ``L^p`` / ``ell^p`` quasi-triangle constant ``max(1, 2^(1/p - 1))``."""
    p_arr = jnp.asarray(p, dtype=jnp.float64)
    return jnp.maximum(1.0, jnp.power(2.0, 1.0 / p_arr - 1.0))


def weierstrass_signal(
    n: int,
    gamma: float,
    *,
    n_terms: int = 20,
) -> jax.Array:
    """Generate a dyadic-periodic Weierstrass function with Hölder regularity ``gamma in (0, 1)``."""
    t = jnp.arange(n, dtype=jnp.float64) / float(n)
    ks = jnp.arange(n_terms, dtype=jnp.float64)
    amps = jnp.power(2.0, -ks * float(gamma))
    freqs = jnp.power(2.0, ks)
    # Sum a_k * cos(2*pi*2^k*t); strictly periodic on [0, 1)
    return jnp.sum(amps[:, None] * jnp.cos(2.0 * math.pi * freqs[:, None] * t[None, :]), axis=0)


def dwt_periodic_decompose(
    x: jax.Array,
    *,
    wavelet: str = "db3",
    max_level: int = 5,
) -> tuple[jax.Array, list[jax.Array]]:
    """Periodized orthogonal 1D DWT using ``lax.conv_general_dilated`` with exact Parseval conservation.

    Returns ``(approx_J, [d_1, d_2, ..., d_J])`` where ``d_1`` is the finest detail scale.
    Requires ``len(x)`` divisible by ``2**max_level`` and at least ``len(lo)`` samples at the coarsest level.
    """
    if max_level < 1:
        raise ValueError(f"max_level must be >= 1, got {max_level}")
    x_arr = jnp.asarray(x)
    n = int(x_arr.shape[0])
    if n % (1 << max_level) != 0:
        raise ValueError(f"Signal length {n} must be divisible by 2^{max_level} = {1 << max_level}.")

    if wavelet == "db3":
        lo, hi = db3_filters(dtype=x_arr.dtype)
    elif wavelet == "haar":
        lo, hi = haar_filters(dtype=x_arr.dtype)
    else:
        raise ValueError(f"Unsupported wavelet {wavelet!r}; expected 'db3' or 'haar'.")

    flt_len = int(lo.shape[0])
    pad_left = flt_len - 2
    lo_k = lo[None, None, :]
    hi_k = hi[None, None, :]

    approx = x_arr[None, None, :]
    details: list[jax.Array] = []
    for lvl in range(1, max_level + 1):
        cur_n = int(approx.shape[-1])
        if cur_n < flt_len:
            raise ValueError(f"Signal too short for {wavelet!r} level {lvl}: length {cur_n} < {flt_len}.")
        padded = jnp.concatenate([approx[:, :, -pad_left:], approx], axis=-1) if pad_left > 0 else approx
        det = lax.conv_general_dilated(padded, hi_k, window_strides=(2,), padding="VALID")
        approx = lax.conv_general_dilated(padded, lo_k, window_strides=(2,), padding="VALID")
        details.append(det[0, 0, :])

    return approx[0, 0, :], details


def besov_wavelet_norm(
    x: jax.Array,
    s: float | jax.Array,
    p: float | jax.Array,
    q: float | None = 2.0,
    *,
    wavelet: str = "db3",
    max_level: int = 6,
    eps: float = 1e-30,
) -> jax.Array:
    """Estimate the empirical 1D Besov ``B^s_{p,q}([0,1])`` wavelet sequence (quasi-)norm.

    Handles both Banach (``p >= 1``) and quasi-Banach (``0 < p < 1``) exponents smoothly.
    Pass ``q=None`` (or ``math.inf``) for the ``B^s_{p,inf}`` supremum norm across scales.
    """
    x_arr = jnp.asarray(x, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
    n = float(x_arr.shape[0])
    # Scale discrete signal by 1/sqrt(N) to match continuous L^2([0, 1]) orthonormal wavelets.
    approx_j, details = dwt_periodic_decompose(x_arr / math.sqrt(n), wavelet=wavelet, max_level=max_level)

    p_arr = jnp.asarray(p, dtype=x_arr.dtype)
    s_arr = jnp.asarray(s, dtype=x_arr.dtype)
    eps_arr = jnp.asarray(eps, dtype=x_arr.dtype)
    j_max = int(round(math.log2(n)))

    def _ell_p(vec: jax.Array) -> jax.Array:
        mag = jnp.sqrt(vec * vec + eps_arr)
        log_mag = jnp.log(mag)
        return jnp.exp(jax.scipy.special.logsumexp(p_arr * log_mag) / p_arr)

    coarse_term = _ell_p(approx_j)
    level_terms = []
    # details[lvl-1] corresponds to resolution index m = j_max - lvl
    for lvl_idx, d_vec in enumerate(details, start=1):
        m = float(j_max - lvl_idx)
        weight = jnp.power(2.0, m * (s_arr + 0.5 - 1.0 / p_arr))
        level_terms.append(weight * _ell_p(d_vec))

    stacked = jnp.stack(level_terms)
    if q is None or math.isinf(float(q)):
        detail_norm = jnp.max(stacked)
    else:
        q_arr = jnp.asarray(q, dtype=x_arr.dtype)
        detail_norm = jnp.exp(jax.scipy.special.logsumexp(q_arr * jnp.log(jnp.maximum(stacked, eps_arr))) / q_arr)
    return coarse_term + detail_norm


def estimate_besov_regularity_exponent(
    x: jax.Array,
    p: float | jax.Array,
    *,
    wavelet: str = "db3",
    min_level: int = 1,
    max_level: int = 6,
    eps: float = 1e-30,
) -> jax.Array:
    """Estimate critical Besov smoothness ``s*(p)`` from periodic wavelet decay across dyadic scales.

    Uses ``log2((mean |d_m|^p)^{1/p}) ~ -m * (s*(p) + 1/2) + const`` where ``m = J - lvl``:
      * Recovers ``gamma`` on Weierstrass functions ``W_gamma`` (uniformly rough across all ``p``).
      * Recovers ``1/p`` on piecewise-smooth jump discontinuities (sparse wavelet footprint!).
    """
    x_arr = jnp.asarray(x, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
    _, details = dwt_periodic_decompose(x_arr, wavelet=wavelet, max_level=max_level)
    p_arr = jnp.asarray(p, dtype=x_arr.dtype)
    eps_arr = jnp.asarray(eps, dtype=x_arr.dtype)

    n = float(x_arr.shape[0])
    j_max = int(round(math.log2(n)))
    ms = []
    log_means = []
    for lvl in range(min_level, max_level + 1):
        d = details[lvl - 1]
        m = float(j_max - lvl)
        mag = jnp.sqrt(d * d + eps_arr)
        log_mag = jnp.log(mag)
        log_lp_mean = (jax.scipy.special.logsumexp(p_arr * log_mag) - math.log(float(d.shape[0]))) / p_arr
        ms.append(m)
        log_means.append(log_lp_mean / math.log(2.0))

    m_arr = jnp.asarray(ms, dtype=x_arr.dtype)
    y_arr = jnp.stack(log_means)
    mc = m_arr - jnp.mean(m_arr)
    slope = jnp.sum((y_arr - jnp.mean(y_arr)) * mc) / jnp.sum(mc * mc)
    return -slope - 0.5


def gagliardo_seminorm(
    x: jax.Array,
    s: float | jax.Array,
    p: float | jax.Array,
    *,
    max_lag: int = 64,
    eps: float = 1e-30,
) -> jax.Array:
    """Compute smooth discrete periodic Gagliardo ``W^{s,p}([0, 1])`` seminorm.

    ``[f]_{W^{s,p}} = (int int |f(u) - f(v)|^p / |u - v|^{1 + s*p} du dv)^{1/p}``.
    """
    x_arr = jnp.asarray(x, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
    n = int(x_arr.shape[0])
    dx = 1.0 / float(n)
    k_max = min(int(max_lag), n // 2)
    s_arr = jnp.asarray(s, dtype=x_arr.dtype)
    p_arr = jnp.asarray(p, dtype=x_arr.dtype)
    eps_arr = jnp.asarray(eps, dtype=x_arr.dtype)

    lags = jnp.arange(1, k_max + 1, dtype=jnp.int32)

    def _lag_contrib(k: jax.Array) -> jax.Array:
        shifted = jnp.roll(x_arr, -k)
        diff_p = jnp.power((shifted - x_arr) ** 2 + eps_arr, 0.5 * p_arr)
        dist = k.astype(x_arr.dtype) * dx
        return jnp.mean(diff_p) / jnp.power(dist, 1.0 + s_arr * p_arr)

    contribs = jax.vmap(_lag_contrib)(lags)
    # Factor of 2 accounts for symmetric (u, v) and (v, u) pairs on periodic [0, 1].
    total_p = 2.0 * dx * jnp.sum(contribs)
    return jnp.power(jnp.maximum(total_p, eps_arr), 1.0 / p_arr)
