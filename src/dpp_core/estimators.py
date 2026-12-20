"""Pure-JAX float64 LRD, MF-DFA, wavelet (db3), and Besov/FLOM estimators."""

from __future__ import annotations

import math

import jax
import jax.lax as lax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

# Exact Daubechies-3 (6-tap, 3 vanishing moments) orthonormal decomposition low-pass filter,
# computed from closed form with a = sqrt(10), b = sqrt(5 + 2*sqrt(10)), norm = 16*sqrt(2).
_DB3_A = math.sqrt(10.0)
_DB3_B = math.sqrt(5.0 + 2.0 * _DB3_A)
_DB3_S = 16.0 * math.sqrt(2.0)
_DB3_DEC_LO = (
    (1.0 + _DB3_A - _DB3_B) / _DB3_S,
    (5.0 + _DB3_A - 3.0 * _DB3_B) / _DB3_S,
    (10.0 - 2.0 * _DB3_A - 2.0 * _DB3_B) / _DB3_S,
    (10.0 - 2.0 * _DB3_A + 2.0 * _DB3_B) / _DB3_S,
    (5.0 + _DB3_A + 3.0 * _DB3_B) / _DB3_S,
    (1.0 + _DB3_A + _DB3_B) / _DB3_S,
)


def db3_filters(dtype: jnp.dtype = jnp.float64) -> tuple[jax.Array, jax.Array]:
    """Return orthonormal Daubechies-3 decomposition ``(low, high)`` filters."""
    lo = jnp.asarray(_DB3_DEC_LO, dtype=dtype)
    n = len(_DB3_DEC_LO)
    signs = jnp.asarray([(-1.0) ** k for k in range(n)], dtype=dtype)
    hi = signs * lo[::-1]
    return lo, hi


def theoretical_mfdfa_hq(
    qs: jax.Array,
    hurst: float | jax.Array,
    alpha: float | jax.Array,
) -> jax.Array:
    """Exact theoretical MF-DFA / Besov-FLOM scaling curve for LFSM.

    Generalizes Kantelhardt et al. (2002, Eq. 27) to LFSM with memory ``d = H - 1/alpha``:
      * ``h(q) = H`` for ``q <= alpha``
      * ``h(q) = H - 1/alpha + 1/q = d + 1/q`` for ``q > alpha``
    """
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    q_arr = jnp.asarray(qs, dtype=dtype)
    h_arr = jnp.asarray(hurst, dtype=dtype)
    a_arr = jnp.asarray(alpha, dtype=dtype)
    q_safe = jnp.where(jnp.abs(q_arr) < 1e-12, jnp.asarray(1.0, dtype=dtype), q_arr)
    return jnp.where(q_arr <= a_arr, h_arr, h_arr - 1.0 / a_arr + 1.0 / q_safe)


def _detrend_projector(scale: int, poly_order: int = 1) -> np.ndarray:
    """Precompute orthonormal polynomial basis matrix ``Q`` for scale ``scale``."""
    t = np.linspace(-1.0, 1.0, scale, dtype=np.float64)
    vander = np.vander(t, N=poly_order + 1, increasing=True)
    q_mat, _ = np.linalg.qr(vander, mode="reduced")
    return q_mat


def mfdfa_fluctuation(
    x: jax.Array,
    scales: tuple[int, ...],
    qs: jax.Array,
    *,
    poly_order: int = 1,
    eps: float = 1e-30,
) -> jax.Array:
    """Compute MF-DFA fluctuation function ``F_q(s)`` of shape ``(len(qs), len(scales))``.

    Uses forward and backward non-overlapping segments of the mean-centered
    integrated profile ``Y_t = cumsum(x - mean(x))`` and precomputed orthonormal
    QR projections. Handles ``q = 0`` continuously via the log-RMS average.
    """
    dtype = x.dtype
    y = jnp.cumsum(x - jnp.mean(x))
    n = y.shape[0]
    q_arr = jnp.asarray(qs, dtype=dtype)
    is_zero = jnp.abs(q_arr) < jnp.asarray(1e-8, dtype=dtype)
    q_safe = jnp.where(is_zero, jnp.asarray(1.0, dtype=dtype), q_arr)
    eps_arr = jnp.asarray(eps, dtype=dtype)

    cols = []
    for s in scales:
        n_seg = n // s
        if n_seg < 1:
            raise ValueError(f"Scale {s} exceeds series length {n}.")
        used = n_seg * s
        q_mat = jnp.asarray(_detrend_projector(s, poly_order=poly_order), dtype=dtype)

        seg_fwd = y[:used].reshape(n_seg, s)
        seg_bwd = y[n - used :].reshape(n_seg, s)
        segs = jnp.concatenate([seg_fwd, seg_bwd], axis=0)  # (2 * n_seg, s)

        coeffs = segs @ q_mat
        resid = segs - coeffs @ q_mat.T
        f2 = jnp.mean(resid * resid, axis=1) + eps_arr  # (2 * n_seg,)

        # Stable computation across all q including negative and q == 0.
        log_f = 0.5 * jnp.log(f2)
        f_q0 = jnp.exp(jnp.mean(log_f))
        f_q_nonzero = jnp.exp(
            (jax.scipy.special.logsumexp(q_safe[:, None] * log_f[None, :], axis=1) - math.log(float(f2.shape[0])))
            / q_safe
        )
        col = jnp.where(is_zero, f_q0, f_q_nonzero)
        cols.append(col)

    return jnp.stack(cols, axis=1)


def _ols_slope(log_x: jax.Array, log_y: jax.Array) -> jax.Array:
    """Compute OLS slope along the last axis of ``log_y`` against 1D ``log_x``."""
    xc = log_x - jnp.mean(log_x)
    denom = jnp.sum(xc * xc)
    yc = log_y - jnp.mean(log_y, axis=-1, keepdims=True)
    return jnp.sum(yc * xc, axis=-1) / denom


def estimate_hurst_mfdfa(
    x: jax.Array,
    scales: tuple[int, ...] = (16, 32, 64, 128, 256, 512),
    qs: jax.Array | None = None,
    *,
    poly_order: int = 1,
) -> jax.Array:
    """Estimate generalized Hurst exponents ``h(q)`` via MF-DFA."""
    dtype = x.dtype
    q_arr = jnp.asarray([0.5, 1.0, 2.0], dtype=dtype) if qs is None else jnp.asarray(qs, dtype=dtype)
    fq = mfdfa_fluctuation(x, scales, q_arr, poly_order=poly_order)
    log_s = jnp.log2(jnp.asarray(scales, dtype=dtype))
    return _ols_slope(log_s, jnp.log2(fq))


def estimate_hurst_dfa(
    x: jax.Array,
    scales: tuple[int, ...] = (16, 32, 64, 128, 256, 512),
    *,
    poly_order: int = 1,
) -> jax.Array:
    """Estimate classical L^2 DFA Hurst exponent ``h(2)``."""
    q2 = jnp.asarray([2.0], dtype=x.dtype)
    return estimate_hurst_mfdfa(x, scales=scales, qs=q2, poly_order=poly_order)[0]


def dwt_db3_details(y: jax.Array, max_level: int = 7) -> list[jax.Array]:
    """Compute orthonormal Daubechies-3 DWT detail coefficients via ``lax.conv_general_dilated``.

    Uses valid boundary-free convolution (stride 2), returning ``[d_1, d_2, ..., d_max_level]``
    where level ``j`` corresponds to physical scale ``2**j``.
    """
    if max_level < 1:
        raise ValueError(f"max_level must be >= 1, got {max_level}")
    lo, hi = db3_filters(dtype=y.dtype)
    lo_k = lo[None, None, :]
    hi_k = hi[None, None, :]

    approx = y[None, None, :]
    details: list[jax.Array] = []
    for lvl in range(1, max_level + 1):
        if approx.shape[-1] < lo.shape[0]:
            raise ValueError(
                f"Signal too short for db3 DWT level {lvl} (length {approx.shape[-1]} < {lo.shape[0]})."
            )
        det = lax.conv_general_dilated(
            approx, hi_k, window_strides=(2,), padding="VALID"
        )
        approx = lax.conv_general_dilated(
            approx, lo_k, window_strides=(2,), padding="VALID"
        )
        details.append(det[0, 0, :])
    return details


def estimate_hurst_wavelet_logabs(
    x: jax.Array,
    *,
    min_level: int = 2,
    max_level: int = 7,
    eps: float = 1e-30,
) -> jax.Array:
    """Estimate self-similarity exponent ``H`` via log-absolute ``db3`` wavelet regression.

    Applied to the integrated profile ``Y_t = cumsum(x - mean(x))`` so that:
      * 3 vanishing moments annihilate quadratic trends in ``Y_t`` (linear trends in ``x_t``).
      * ``E[log2|d_{j,k}|] = j*(H + 1/2) + const`` exists for **all** ``alpha in (0, 2]``
        (Stoev, Pipiras & Taqqu 2002).
    """
    y = jnp.cumsum(x - jnp.mean(x))
    details = dwt_db3_details(y, max_level=max_level)
    levels = jnp.arange(min_level, max_level + 1, dtype=x.dtype)
    eps_arr = jnp.asarray(eps, dtype=x.dtype)
    log_abs_means = jnp.stack(
        [jnp.mean(jnp.log2(jnp.sqrt(d * d + eps_arr))) for d in details[min_level - 1 : max_level]]
    )
    slope = _ols_slope(levels, log_abs_means)
    return slope - 0.5


def besov_flom_level_norms(
    x: jax.Array,
    p: float | jax.Array,
    *,
    min_level: int = 2,
    max_level: int = 7,
    eps: float = 1e-30,
) -> jax.Array:
    """Compute smooth FLOM/Besov per-level mean ``db3`` wavelet norms ``(mean |d_j|^p)^{1/p}``."""
    y = jnp.cumsum(x - jnp.mean(x))
    details = dwt_db3_details(y, max_level=max_level)
    p_arr = jnp.asarray(p, dtype=x.dtype)
    eps_arr = jnp.asarray(eps, dtype=x.dtype)
    norms = []
    for d in details[min_level - 1 : max_level]:
        mag = jnp.sqrt(d * d + eps_arr)
        log_mag = jnp.log(mag)
        n_j = float(d.shape[0])
        log_norm = (jax.scipy.special.logsumexp(p_arr * log_mag) - math.log(n_j)) / p_arr
        norms.append(jnp.exp(log_norm))
    return jnp.stack(norms)


def estimate_besov_flom_hurst(
    x: jax.Array,
    p: float | jax.Array,
    *,
    min_level: int = 2,
    max_level: int = 7,
    eps: float = 1e-30,
) -> jax.Array:
    """Estimate scaling exponent ``s*(p)`` from smooth FLOM/Besov ``db3`` wavelet norms.

    Recovers ``H`` when ``p < alpha`` and crosses over to ``H - 1/alpha + 1/p``
    when ``p > alpha`` (mirroring MF-DFA's heavy-tail crossover).
    """
    levels = jnp.arange(min_level, max_level + 1, dtype=x.dtype)
    norms = besov_flom_level_norms(x, p, min_level=min_level, max_level=max_level, eps=eps)
    return _ols_slope(levels, jnp.log2(norms)) - 0.5


def diagnose_false_lrd_via_shuffle(
    key: jax.Array,
    x: jax.Array,
    *,
    min_level: int = 2,
    max_level: int = 7,
    n_shuffles: int = 8,
    d_threshold: float = 0.08,
) -> dict[str, jax.Array]:
    """Separate true memory ``d = H - 1/alpha`` from heavy-tail self-similarity ``1/alpha``.

    Randomly permuting increments destroys temporal dependence (forcing ``d -> 0``)
    while preserving the exact marginal ``alpha``-stable tail law, so
    ``H_shuffled -> 1/alpha`` and ``d_hat = H_orig - H_shuffled``.
    """
    h_orig = estimate_hurst_wavelet_logabs(x, min_level=min_level, max_level=max_level)
    keys = jr.split(key, n_shuffles)

    def _one_shuffle(k: jax.Array) -> jax.Array:
        perm = jr.permutation(k, x.shape[0])
        return estimate_hurst_wavelet_logabs(x[perm], min_level=min_level, max_level=max_level)

    h_shuf_all = jax.vmap(_one_shuffle)(keys)
    h_shuf = jnp.mean(h_shuf_all)
    h_shuf_std = jnp.std(h_shuf_all)
    d_hat = h_orig - h_shuf
    alpha_implied = 1.0 / jnp.clip(h_shuf, 0.5, 5.0)
    is_false_lrd = jnp.abs(d_hat) < jnp.asarray(d_threshold, dtype=x.dtype)
    return {
        "h_orig": h_orig,
        "h_shuffled": h_shuf,
        "h_shuffled_std": h_shuf_std,
        "d_hat": d_hat,
        "alpha_implied": alpha_implied,
        "is_false_lrd": is_false_lrd,
    }
