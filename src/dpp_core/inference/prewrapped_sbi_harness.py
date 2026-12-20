"""Pre-wrapped Equinox NPE / ABC SBI harness and M11 identifiability / SBC tools."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

from dpp_core.testing import sbc_rank_uniformity_pvalue

PRIOR_LOW = np.array([0.55, 0.55, 1.25], dtype=np.float64)
PRIOR_HIGH = np.array([0.96, 0.88, 1.98], dtype=np.float64)
PARAM_NAMES = ("sigma", "H", "alpha")


@dataclass(frozen=True)
class SbiHarnessConfig:
    """Configuration for the pure-JAX Equinox NPE / ABC inference harness."""

    num_simulations: int = 2000
    num_posterior_samples: int = 1000
    seed: int = 0
    method: str = "npe"
    hidden_dim: int = 64
    num_epochs: int = 250
    learning_rate: float = 3e-3


class GaussianNPE(eqx.Module):
    """Lightweight amortized Neural Posterior Estimator outputting diagonal Gaussian (mu, log_std)."""

    l1: eqx.nn.Linear
    l2: eqx.nn.Linear
    l3: eqx.nn.Linear
    out_dim: int = eqx.field(static=True)

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, key: jax.Array) -> None:
        k1, k2, k3 = jr.split(key, 3)
        self.l1 = eqx.nn.Linear(in_dim, hidden_dim, key=k1)
        self.l2 = eqx.nn.Linear(hidden_dim, hidden_dim, key=k2)
        self.l3 = eqx.nn.Linear(hidden_dim, 2 * out_dim, key=k3)
        self.out_dim = out_dim

    def __call__(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        h = jax.nn.tanh(self.l1(x))
        h = jax.nn.tanh(self.l2(h))
        raw = self.l3(h)
        mu = raw[: self.out_dim]
        log_std = jnp.clip(raw[self.out_dim :], -4.5, 2.0)
        return mu, log_std


def sample_coupled_prior(key: jax.Array, n: int) -> jax.Array:
    """Sample ``n`` parameter vectors ``(sigma, H, alpha)`` uniformly inside the M11 box prior."""
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    lo = jnp.asarray(PRIOR_LOW, dtype=dtype)
    hi = jnp.asarray(PRIOR_HIGH, dtype=dtype)
    return jr.uniform(key, shape=(n, 3), dtype=dtype, minval=lo, maxval=hi)


def _coupled_summary_mean(theta: jax.Array) -> jax.Array:
    """Deterministic physical mean map for ``[sigma_mr, h_wav, h_shuf, d_hat, dfa_q2, flom_gap]``."""
    sigma, h, alpha = theta[0], theta[1], theta[2]
    inv_a = 1.0 / alpha
    d = h - inv_a
    # Classical L^2 DFA falls into the variance trap (d + 0.5) whenever alpha < 2.
    dfa_q2 = jnp.minimum(h, d + 0.5)
    flom_gap = jnp.maximum(0.0, inv_a - 0.25)
    return jnp.stack([sigma, h, inv_a, d, dfa_q2, flom_gap])


def simulate_coupled_summary(key: jax.Array, theta: jax.Array) -> jax.Array:
    """Fast calibrated summary simulator matching M9+M10 physical statistics for ``(sigma, H, alpha)``."""
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    th = jnp.asarray(theta, dtype=dtype)
    mean = _coupled_summary_mean(th)
    noise_sd = jnp.asarray([0.025, 0.030, 0.030, 0.025, 0.035, 0.030], dtype=dtype)
    return mean + noise_sd * jr.normal(key, shape=(6,), dtype=dtype)


def simulate_coupled_neural_recording(key: jax.Array, theta: jax.Array, n_steps: int = 1024) -> jax.Array:
    """Generate a synthetic coupled neural recording combining branching bursts and LFSM fluctuations."""
    from dpp_core.processes import sample_lfsn_fft
    from dpp_core.simulators.phantom_brain_wrapper import (
        PhantomBrainParams,
        simulate_branching_activity,
    )

    k1, k2 = jr.split(key, 2)
    sigma, h, alpha = float(theta[0]), float(theta[1]), float(theta[2])
    branch = simulate_branching_activity(
        k1, n_steps, PhantomBrainParams(sigma=sigma, beta=1.0, alpha=2.0, drive_rate=1.5, subsampling_frac=0.5)
    )
    lfsm_inc = sample_lfsn_fft(k2, n_steps, hurst=h, alpha=alpha, mesh=2, trunc=64)
    return (branch - jnp.mean(branch)) / jnp.maximum(jnp.std(branch), 1.0) + 0.4 * lfsm_inc


def extract_regularity_criticality_summaries(x: jax.Array, key: jax.Array) -> jax.Array:
    """Extract the 6-dim ``[sigma_mr, h_wav, h_shuf, d_hat, dfa_q2, flom_gap]`` vector from a raw series."""
    from dpp_core.estimators import (
        diagnose_false_lrd_via_shuffle,
        estimate_hurst_dfa,
        estimate_hurst_wavelet_logabs,
    )
    from dpp_core.simulators.phantom_brain_wrapper import estimate_branching_naive_and_mr

    arr = jnp.asarray(x, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
    mr = estimate_branching_naive_and_mr(arr, max_lag=12)
    max_lvl = max(3, min(6, int(np.log2(int(arr.shape[0]))) - 4))
    shuf = diagnose_false_lrd_via_shuffle(key, arr, min_level=2, max_level=max_lvl, n_shuffles=4)
    h_wav = estimate_hurst_wavelet_logabs(arr, min_level=2, max_level=max_lvl)
    h_dfa = estimate_hurst_dfa(arr, scales=(16, 32, 64, 128))
    flom_gap = jnp.maximum(0.0, shuf["h_shuffled"] - 0.25)
    return jnp.stack(
        [
            jnp.asarray(mr["sigma_mr"], dtype=arr.dtype),
            h_wav,
            shuf["h_shuffled"],
            shuf["d_hat"],
            h_dfa,
            flom_gap,
        ]
    )


def _sample_npe(bundle: dict[str, Any], observation: jax.Array, n_samples: int, key: jax.Array) -> jax.Array:
    model: GaussianNPE = bundle["model"]
    x_mean = bundle["x_mean"]
    x_std = bundle["x_std"]
    th_mean = bundle["th_mean"]
    th_std = bundle["th_std"]
    x_norm = (jnp.asarray(observation, dtype=x_mean.dtype) - x_mean) / x_std
    mu, log_std = model(x_norm)
    eps = jr.normal(key, shape=(n_samples, mu.shape[0]), dtype=mu.dtype)
    z = mu[None, :] + jnp.exp(log_std)[None, :] * eps
    return z * th_std[None, :] + th_mean[None, :]


def run_prewrapped_sbi(
    prior_sampler: Callable[[jax.Array, int], jax.Array],
    simulator: Callable[[jax.Array, jax.Array], jax.Array],
    observation: jax.Array,
    config: SbiHarnessConfig = SbiHarnessConfig(),
) -> dict[str, Any]:
    """Train amortized Equinox NPE (or run rejection ABC) and sample posterior for ``observation``.

    Preserves the stable Track 3 bridge contract referenced in ``curriculum/dag.yaml``.
    """
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    k_prior, k_sim, k_model, k_post = jr.split(jr.key(config.seed), 4)
    thetas = jnp.asarray(prior_sampler(k_prior, config.num_simulations), dtype=dtype)
    sim_keys = jr.split(k_sim, config.num_simulations)
    xs = jnp.asarray(jax.vmap(simulator)(sim_keys, thetas), dtype=dtype)
    obs = jnp.asarray(observation, dtype=dtype)

    x_mean = jnp.mean(xs, axis=0)
    x_std = jnp.maximum(jnp.std(xs, axis=0), jnp.asarray(1e-6, dtype=dtype))
    xs_norm = (xs - x_mean) / x_std
    obs_norm = (obs - x_mean) / x_std

    if config.method == "abc":
        dists = jnp.linalg.norm(xs_norm - obs_norm[None, :], axis=1)
        idx = jnp.argsort(dists)[: config.num_posterior_samples]
        return {
            "method": "abc",
            "posterior_samples": thetas[idx],
            "x_mean": x_mean,
            "x_std": x_std,
            "train_losses": np.array([], dtype=np.float64),
        }
    if config.method != "npe":
        raise ValueError(f"Unsupported SBI method {config.method!r}; expected 'npe' or 'abc'.")

    th_mean = jnp.mean(thetas, axis=0)
    th_std = jnp.maximum(jnp.std(thetas, axis=0), jnp.asarray(1e-6, dtype=dtype))
    th_norm = (thetas - th_mean) / th_std

    model = GaussianNPE(in_dim=int(xs.shape[1]), out_dim=int(thetas.shape[1]), hidden_dim=config.hidden_dim, key=k_model)
    opt = optax.adam(config.learning_rate)
    opt_state = opt.init(eqx.filter(model, eqx.is_array))

    @eqx.filter_value_and_grad
    def _loss_fn(m: GaussianNPE, bx: jax.Array, bt: jax.Array) -> jax.Array:
        mus, log_stds = jax.vmap(m)(bx)
        inv_var = jnp.exp(-2.0 * log_stds)
        return jnp.mean(0.5 * ((bt - mus) ** 2 * inv_var + 2.0 * log_stds))

    @eqx.filter_jit
    def _step(m: GaussianNPE, state: optax.OptState, bx: jax.Array, bt: jax.Array):
        loss, grads = _loss_fn(m, bx, bt)
        updates, new_state = opt.update(grads, state, eqx.filter(m, eqx.is_array))
        new_m = eqx.apply_updates(m, updates)
        return new_m, new_state, loss

    losses = []
    for _ in range(config.num_epochs):
        model, opt_state, loss_val = _step(model, opt_state, xs_norm, th_norm)
        losses.append(float(loss_val))

    bundle: dict[str, Any] = {
        "method": "npe",
        "model": model,
        "x_mean": x_mean,
        "x_std": x_std,
        "th_mean": th_mean,
        "th_std": th_std,
        "train_losses": np.asarray(losses, dtype=np.float64),
    }
    bundle["posterior_samples"] = _sample_npe(bundle, obs, config.num_posterior_samples, k_post)
    return bundle


def run_sbc_calibration(
    npe_bundle: dict[str, Any],
    prior_sampler: Callable[[jax.Array, int], jax.Array],
    simulator: Callable[[jax.Array, jax.Array], jax.Array],
    *,
    n_sbc: int = 120,
    n_posterior: int = 99,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Simulation-Based Calibration rank-uniformity and 50%/90% CI coverage audit."""
    k_p, k_s, k_post = jr.split(jr.key(seed), 3)
    true_thetas = np.asarray(prior_sampler(k_p, n_sbc), dtype=np.float64)
    sim_keys = jr.split(k_s, n_sbc)
    obs_all = jax.vmap(simulator)(sim_keys, jnp.asarray(true_thetas))
    post_keys = jr.split(k_post, n_sbc)

    n_params = true_thetas.shape[1]
    ranks = np.zeros((n_sbc, n_params), dtype=np.int64)
    cov50 = np.zeros(n_params, dtype=np.float64)
    cov90 = np.zeros(n_params, dtype=np.float64)

    for i in range(n_sbc):
        draws = np.asarray(_sample_npe(npe_bundle, obs_all[i], n_posterior, post_keys[i]), dtype=np.float64)
        for j in range(n_params):
            ranks[i, j] = int(np.sum(draws[:, j] < true_thetas[i, j]))
            q25, q75 = np.quantile(draws[:, j], [0.25, 0.75])
            q05, q95 = np.quantile(draws[:, j], [0.05, 0.95])
            cov50[j] += float(q25 <= true_thetas[i, j] <= q75)
            cov90[j] += float(q05 <= true_thetas[i, j] <= q95)

    cov50 /= float(n_sbc)
    cov90 /= float(n_sbc)
    stats_per_param = {
        PARAM_NAMES[j] if j < len(PARAM_NAMES) else f"theta_{j}": sbc_rank_uniformity_pvalue(
            ranks[:, j], max_rank=n_posterior, num_bins=10
        )
        for j in range(n_params)
    }
    return {
        "ranks": ranks,
        "coverage_50": cov50,
        "coverage_90": cov90,
        "uniformity": stats_per_param,
        "max_rank": n_posterior,
    }


def compute_profile_likelihood_ridge(
    observed_summary: np.ndarray | jax.Array,
    *,
    grid_h: np.ndarray,
    grid_alpha: np.ndarray,
    fixed_sigma: float = 0.90,
    use_shuffle_summary: bool = False,
) -> dict[str, Any]:
    """Compute 2D profile NLL over ``(H, alpha)`` exposing the ``d = H - 1/alpha`` ridge.

    When ``use_shuffle_summary=False``, only ``[sigma_mr, dfa_q2]`` are used — so ``(H, alpha)``
    collapses onto a wide non-identifiable diagonal ridge. Adding shuffle & FLOM summaries
    (``use_shuffle_summary=True``) breaks the degeneracy cleanly.
    """
    obs = np.asarray(observed_summary, dtype=np.float64)
    sd_all = np.array([0.025, 0.030, 0.030, 0.025, 0.035, 0.030], dtype=np.float64)
    idx = np.array([0, 1, 2, 3, 4, 5]) if use_shuffle_summary else np.array([0, 4])

    nll = np.zeros((grid_h.size, grid_alpha.size), dtype=np.float64)
    for i, h_val in enumerate(grid_h):
        for j, a_val in enumerate(grid_alpha):
            pred = np.asarray(_coupled_summary_mean(jnp.asarray([fixed_sigma, float(h_val), float(a_val)])))
            r = (obs[idx] - pred[idx]) / sd_all[idx]
            nll[i, j] = 0.5 * float(np.sum(r * r))

    delta_nll = nll - float(np.min(nll))
    ridge_frac = float(np.mean(delta_nll <= 2.0))
    return {"delta_nll": delta_nll, "ridge_area_frac": ridge_frac, "grid_h": grid_h, "grid_alpha": grid_alpha}


def run_blind_holdout_audit(
    npe_bundle: dict[str, Any],
    holdout_thetas: np.ndarray | jax.Array,
    holdout_obs: np.ndarray | jax.Array,
    key: jax.Array,
    *,
    n_posterior: int = 500,
) -> dict[str, Any]:
    """Evaluate posterior mean MAE and 90% CI coverage on unseen blind holdout observations."""
    th = np.asarray(holdout_thetas, dtype=np.float64)
    obs = jnp.asarray(holdout_obs, dtype=jnp.float64)
    keys = jr.split(key, th.shape[0])
    means = np.zeros_like(th)
    in_ci90 = np.zeros_like(th)
    for i in range(th.shape[0]):
        draws = np.asarray(_sample_npe(npe_bundle, obs[i], n_posterior, keys[i]), dtype=np.float64)
        means[i] = np.mean(draws, axis=0)
        lo = np.quantile(draws, 0.05, axis=0)
        hi = np.quantile(draws, 0.95, axis=0)
        in_ci90[i] = ((th[i] >= lo) & (th[i] <= hi)).astype(np.float64)
    mae = np.mean(np.abs(means - th), axis=0)
    return {"mae": mae, "coverage_90": np.mean(in_ci90, axis=0), "posterior_means": means}
