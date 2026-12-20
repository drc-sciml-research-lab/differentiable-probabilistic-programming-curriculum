"""Criticality-tunable phantom-brain simulator, CSN power-law audit, and MR subsampling estimator (M10)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from scipy import stats


@dataclass(frozen=True)
class PhantomBrainParams:
    """Parameters of the branching/criticality phantom-brain simulator."""

    sigma: float = 0.98
    beta: float = 1.0
    alpha: float = 2.0
    drive_rate: float = 1.0
    subsampling_frac: float = 1.0


def simulate_branching_activity(
    key: jax.Array,
    n_steps: int,
    params: PhantomBrainParams = PhantomBrainParams(),
) -> jax.Array:
    """Backwards-compatible Poisson branching simulator interface referenced in ``curriculum/dag.yaml``."""
    keys = jr.split(key, n_steps)
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32

    def _step(carry: jax.Array, k: jax.Array) -> tuple[jax.Array, jax.Array]:
        k_prop, k_obs = jr.split(k, 2)
        lam = jnp.maximum(params.sigma * carry + params.drive_rate, 1e-6)
        nxt = jr.poisson(k_prop, lam).astype(dtype)
        obs = jr.binomial(k_obs, n=nxt.astype(jnp.int32), p=params.subsampling_frac).astype(dtype)
        return nxt, obs

    init = jnp.asarray(params.drive_rate, dtype=dtype)
    _, activity = jax.lax.scan(_step, init, keys)
    return activity


def simulate_phantom_brain(
    key: jax.Array,
    n_steps: int,
    params: PhantomBrainParams = PhantomBrainParams(),
) -> dict[str, jax.Array]:
    """Simulate full and binomially subsampled phantom-brain activity parameterized by ``(sigma, beta, alpha)``.

    * ``sigma``: branching ratio (critical point at ``sigma -> 1^-``).
    * ``beta``: Markovian weight in ``(0, 1]`` (``beta < 1`` mixes in a slow adaptation trace).
    * ``alpha``: external drive stability index (``alpha = 2`` yields constant Poisson drive;
      ``alpha < 2`` adds rectified heavy-tailed ``alpha``-stable bursts for mimicry tests).
    * ``subsampling_frac``: binomial electrode observation probability ``p_obs in (0, 1]``.
    """
    from dpp_core.processes import sample_alpha_stable

    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    keys = jr.split(key, n_steps)
    beta = float(params.beta)
    alpha = float(params.alpha)
    p_obs = float(params.subsampling_frac)

    if alpha < 2.0:
        k_drv, k_scan = jr.split(key, 2)
        bursts = jnp.abs(sample_alpha_stable(k_drv, (n_steps,), alpha=alpha, beta=0.0, scale=0.35))
        ext_drive = jnp.minimum(params.drive_rate + bursts, 1e4)
        keys = jr.split(k_scan, n_steps)
    else:
        ext_drive = jnp.full((n_steps,), params.drive_rate, dtype=dtype)

    def _step(carry: tuple[jax.Array, jax.Array], inp: tuple[jax.Array, jax.Array]):
        a_prev, slow_prev = carry
        k_step, drv = inp
        k_prop, k_obs = jr.split(k_step, 2)
        eff_prev = beta * a_prev + (1.0 - beta) * slow_prev
        lam = jnp.clip(params.sigma * eff_prev + drv, 1e-6, 1e6)
        a_next = jr.poisson(k_prop, lam).astype(dtype)
        slow_next = 0.9 * slow_prev + 0.1 * a_next
        obs = jr.binomial(k_obs, n=jnp.minimum(a_next, 1e8).astype(jnp.int32), p=p_obs).astype(dtype)
        return (a_next, slow_next), (a_next, obs)

    init_val = jnp.asarray(params.drive_rate / max(1.0 - params.sigma, 0.05), dtype=dtype)
    _, (true_act, obs_act) = jax.lax.scan(_step, (init_val, init_val), (keys, ext_drive))
    return {"true_activity": true_act, "observed_activity": obs_act}


def extract_avalanches(activity: np.ndarray | jax.Array, threshold: float = 0.0) -> dict[str, np.ndarray]:
    """Extract contiguous suprathreshold avalanche sizes (sum above threshold) and durations."""
    a = np.asarray(activity, dtype=np.float64)
    active = a > threshold
    sizes: list[float] = []
    durations: list[int] = []
    cur_size = 0.0
    cur_dur = 0
    for val, flag in zip(a, active, strict=True):
        if flag:
            cur_size += float(val - threshold)
            cur_dur += 1
        elif cur_dur > 0:
            sizes.append(cur_size)
            durations.append(cur_dur)
            cur_size = 0.0
            cur_dur = 0
    if cur_dur > 0:
        sizes.append(cur_size)
        durations.append(cur_dur)
    return {
        "sizes": np.asarray(sizes, dtype=np.float64),
        "durations": np.asarray(durations, dtype=np.int64),
    }


def _vuong_llr(ll_a: np.ndarray, ll_b: np.ndarray) -> tuple[float, float]:
    """Compute Vuong log-likelihood ratio sum and two-sided normal p-value."""
    diff = ll_a - ll_b
    n = diff.size
    llr = float(np.sum(diff))
    sd = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    if sd < 1e-12:
        return llr, 1.0
    z = llr / (math.sqrt(float(n)) * sd)
    pval = float(math.erfc(abs(z) / math.sqrt(2.0)))
    return llr, pval


def csn_powerlaw_audit(sizes: np.ndarray | jax.Array, *, x_min: float | None = None) -> dict[str, float]:
    """Clauset-Shalizi-Newman (2009) power-law MLE, KS fit, and Vuong LLR tests vs. null laws.

    Tests ``p(x) = ((tau - 1) / x_min) * (x / x_min)^(-tau)`` against:
      * Shifted exponential on ``[x_min, inf)``.
      * Left-truncated lognormal on ``[x_min, inf)``.
    Positive ``llr_vs_*`` favors the power-law; negative favors the alternative null.
    """
    s = np.asarray(sizes, dtype=np.float64)
    s = s[np.isfinite(s) & (s > 0.0)]
    if s.size < 20:
        raise ValueError(f"Need at least 20 positive avalanche sizes for CSN audit, got {s.size}.")

    if x_min is None:
        cands = np.unique(np.quantile(s, np.linspace(0.05, 0.70, 14)))
        best_ks = math.inf
        best_xm = float(cands[0])
        for xm in cands:
            tail = s[s >= xm]
            if tail.size < 20:
                continue
            log_r = np.log(tail / xm)
            denom = float(np.sum(log_r))
            if denom <= 1e-12:
                continue
            tau = 1.0 + float(tail.size) / denom
            xs_sorted = np.sort(tail)
            emp_cdf = np.arange(1, tail.size + 1, dtype=np.float64) / float(tail.size)
            theo_cdf = 1.0 - np.power(xs_sorted / xm, -(tau - 1.0))
            ks = float(np.max(np.abs(emp_cdf - theo_cdf)))
            if ks < best_ks:
                best_ks = ks
                best_xm = float(xm)
        xm_val = best_xm
    else:
        xm_val = float(x_min)

    tail = s[s >= xm_val]
    n = tail.size
    if n < 10:
        raise ValueError(f"Too few samples above x_min={xm_val} (n={n}).")
    log_r = np.log(tail / xm_val)
    tau_hat = 1.0 + float(n) / max(float(np.sum(log_r)), 1e-12)

    xs_sorted = np.sort(tail)
    emp_cdf = np.arange(1, n + 1, dtype=np.float64) / float(n)
    theo_cdf = 1.0 - np.power(xs_sorted / xm_val, -(tau_hat - 1.0))
    ks_stat = float(np.max(np.abs(emp_cdf - theo_cdf)))

    # Log-likelihoods on [x_min, inf)
    ll_pl = math.log(max(tau_hat - 1.0, 1e-12)) - math.log(xm_val) - tau_hat * log_r

    mean_excess = max(float(np.mean(tail - xm_val)), 1e-12)
    lam = 1.0 / mean_excess
    ll_exp = math.log(lam) - lam * (tail - xm_val)

    lx = np.log(tail)
    mu = float(np.mean(lx))
    sig = max(float(np.std(lx, ddof=0)), 1e-6)
    z_min = (math.log(xm_val) - mu) / sig
    log_norm_c = float(stats.norm.logsf(z_min))
    ll_ln = -lx - math.log(sig) - 0.5 * math.log(2.0 * math.pi) - 0.5 * ((lx - mu) / sig) ** 2 - log_norm_c

    llr_exp, p_exp = _vuong_llr(ll_pl, ll_exp)
    llr_ln, p_ln = _vuong_llr(ll_pl, ll_ln)
    return {
        "tau_hat": float(tau_hat),
        "x_min": float(xm_val),
        "n_tail": float(n),
        "ks_stat": ks_stat,
        "llr_vs_exp": llr_exp,
        "p_vs_exp": p_exp,
        "llr_vs_lognorm": llr_ln,
        "p_vs_lognorm": p_ln,
        "prefers_powerlaw_over_exp": float(llr_exp > 0.0 and p_exp < 0.05),
    }


def estimate_branching_naive_and_mr(
    activity: np.ndarray | jax.Array,
    *,
    max_lag: int = 15,
) -> dict[str, Any]:
    """Compare naive lag-1 ``sigma_naive = r_1 / r_0`` vs. Wilting-Priesemann (2018) MR estimator.

    Under binomial subsampling ``p_obs < 1``, ``r_0`` is inflated by observation noise while
    ``r_k = p_obs^2 * Var(A) * sigma^k`` for all ``k >= 1``. Skipping ``k = 0`` in the log-linear
    fit ``log(r_k) = log(b) + k * log(sigma_MR)`` recovers the true branching ratio ``sigma``.
    """
    a = np.asarray(activity, dtype=np.float64)
    ac = a - np.mean(a)
    n = ac.size
    r_k = np.array([float(np.dot(ac[: n - k], ac[k:]) / float(n - k)) for k in range(max_lag + 1)])
    r0 = max(r_k[0], 1e-15)
    sigma_naive = float(np.clip(r_k[1] / r0, 0.0, 1.5))

    # Fit weighted log(r_k) = c + k * log(sigma_mr) over contiguous lags k >= 1 with r_k > 0.02 * r_1.
    # Weighting by r_k^2 (exact Gauss-Newton weighting for exponential decay) prevents noisy tail lags
    # from biasing fast-decaying subcritical estimates upward while preserving exact subsampling invariance.
    ks: list[int] = []
    ys: list[float] = []
    ws: list[float] = []
    r_floor = max(0.02 * r_k[1], 1e-12) if r_k[1] > 0.0 else 0.0
    for k in range(1, max_lag + 1):
        if r_k[k] > r_floor:
            ks.append(k)
            ys.append(math.log(r_k[k]))
            ws.append(r_k[k] ** 2)
        else:
            break
    if len(ks) < 2:
        ks = [k for k in range(1, max_lag + 1) if r_k[k] > 0.0]
        ys = [math.log(r_k[k]) for k in ks]
        ws = [r_k[k] ** 2 for k in ks]

    if len(ks) >= 2:
        k_arr = np.asarray(ks, dtype=np.float64)
        y_arr = np.asarray(ys, dtype=np.float64)
        w_arr = np.asarray(ws, dtype=np.float64)
        w_sum = max(float(np.sum(w_arr)), 1e-30)
        k_mean = float(np.sum(w_arr * k_arr) / w_sum)
        y_mean = float(np.sum(w_arr * y_arr) / w_sum)
        denom = float(np.sum(w_arr * (k_arr - k_mean) ** 2))
        slope = float(np.sum(w_arr * (k_arr - k_mean) * (y_arr - y_mean)) / max(denom, 1e-30))
        intercept = y_mean - slope * k_mean
        sigma_mr = float(np.clip(math.exp(slope), 0.0, 1.2))
        intercept_b = float(math.exp(intercept))
    else:
        sigma_mr = sigma_naive
        intercept_b = float(r0)

    return {
        "sigma_naive": sigma_naive,
        "sigma_mr": sigma_mr,
        "r_k": r_k,
        "lags_used": np.asarray(ks, dtype=np.int64),
        "intercept_b": intercept_b,
        "subsampling_ratio": float(sigma_naive / max(sigma_mr, 1e-6)),
    }


def criticality_mimicry_audit(key: jax.Array, signal: np.ndarray | jax.Array) -> dict[str, Any]:
    """Unified M9+M10 diagnostic distinguishing true branching criticality from heavy-tail mimicry."""
    from dpp_core.estimators import diagnose_false_lrd_via_shuffle

    arr = np.asarray(signal, dtype=np.float64)
    n_pow2 = min(arr.size, 4096)
    x_jax = jnp.asarray(arr[:n_pow2], dtype=jnp.float64)
    max_lvl = max(3, min(7, int(math.log2(n_pow2)) - 4))
    shuf = diagnose_false_lrd_via_shuffle(key, x_jax, min_level=2, max_level=max_lvl, n_shuffles=6)
    mr = estimate_branching_naive_and_mr(arr, max_lag=12)

    h_shuf = float(shuf["h_shuffled"])
    d_hat = float(shuf["d_hat"])
    sigma_mr = mr["sigma_mr"]
    is_heavy_tail_mimic = bool(h_shuf > 0.62 and abs(d_hat) < 0.08)

    if is_heavy_tail_mimic:
        label = "heavy_tail_mimicry"
    elif sigma_mr >= 0.88:
        label = "critical_branching"
    elif sigma_mr >= 0.45:
        label = "subcritical_branching"
    else:
        label = "non_critical_null"

    return {
        "label": label,
        "sigma_naive": mr["sigma_naive"],
        "sigma_mr": sigma_mr,
        "h_orig": float(shuf["h_orig"]),
        "h_shuffled": h_shuf,
        "d_hat": d_hat,
        "alpha_implied": float(shuf["alpha_implied"]),
        "is_heavy_tail_mimic": is_heavy_tail_mimic,
    }
