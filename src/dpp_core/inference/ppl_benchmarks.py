"""NumPyro, BlackJAX NUTS, tempered SMC, ELBO variance, and SBC benchmarks (M6)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import blackjax
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import SVI, Trace_ELBO
from numpyro.optim import Adam as NpAdam

from dpp_core.inference.prewrapped_sbi_harness import (
    SbiHarnessConfig,
    run_prewrapped_sbi,
    run_sbc_calibration,
)
from dpp_core.testing import sbc_rank_uniformity_pvalue


def _run_blackjax_nuts(
    key: jax.Array,
    logdensity: Callable[[jax.Array], jax.Array],
    init_pos: jax.Array,
    *,
    n_warmup: int,
    n_samples: int,
) -> dict[str, Any]:
    k_warm, k_samp = jr.split(key, 2)
    warmup = blackjax.window_adaptation(blackjax.nuts, logdensity)
    (state, params), _ = warmup.run(k_warm, init_pos, num_steps=n_warmup)
    kernel = blackjax.nuts(logdensity, **params).step

    def _one_step(st: Any, k: jax.Array) -> tuple[Any, tuple[jax.Array, jax.Array]]:
        nxt, info = kernel(k, st)
        return nxt, (nxt.position, info.num_integration_steps)

    keys = jr.split(k_samp, n_samples)
    _, (positions, n_steps) = jax.lax.scan(_one_step, state, keys)
    pos_np = np.asarray(positions, dtype=np.float64)
    pc = pos_np - np.mean(pos_np)
    denom = float(np.dot(pc, pc))
    acf1 = float(np.dot(pc[:-1], pc[1:]) / max(denom, 1e-12))
    return {
        "samples": pos_np,
        "acf1": acf1,
        "max_abs": float(np.max(np.abs(pos_np))),
        "mean_leapfrog_steps": float(np.mean(np.asarray(n_steps))),
        "step_size": float(params["step_size"]),
    }


def diagnose_hmc_heavy_tail_ergodicity(
    key: jax.Array,
    *,
    n_samples: int = 500,
    n_warmup: int = 250,
) -> dict[str, Any]:
    """Contrast BlackJAX NUTS mixing on Gaussian N(0, 1) vs. heavy-tailed Cauchy(0, 1).

    Livingstone et al. (2019) prove that standard HMC loses geometric ergodicity when
    the target tail decays slower than exp(-|x|), causing sticky excursions and inflated
    leapfrog step counts on Student-t(df=1) / Cauchy targets.
    """
    k_g, k_c = jr.split(key, 2)
    logp_gauss = lambda x: -0.5 * x * x  # noqa: E731
    logp_cauchy = lambda x: -jnp.log1p(x * x)  # noqa: E731
    init = jnp.asarray(0.1, dtype=jnp.float64)

    res_g = _run_blackjax_nuts(k_g, logp_gauss, init, n_warmup=n_warmup, n_samples=n_samples)
    res_c = _run_blackjax_nuts(k_c, logp_cauchy, init, n_warmup=n_warmup, n_samples=n_samples)
    return {
        "gaussian": res_g,
        "cauchy": res_c,
        "leapfrog_ratio": res_c["mean_leapfrog_steps"] / max(res_g["mean_leapfrog_steps"], 1e-6),
        "tail_excursion_ratio": res_c["max_abs"] / max(res_g["max_abs"], 1e-6),
    }


def compare_pathwise_vs_score_elbo_grad(
    key: jax.Array,
    mu: float = 0.5,
    log_sigma: float = -0.2,
    *,
    n_mc: int = 512,
    n_trials: int = 20,
) -> dict[str, Any]:
    """Compare pathwise (reparameterization) vs. REINFORCE ELBO gradient variance + NumPyro SVI fit."""
    target_mean = 2.0
    target_sd = 0.5
    inv_var_t = 1.0 / (target_sd**2)
    mu_arr = jnp.asarray(mu, dtype=jnp.float64)
    ls_arr = jnp.asarray(log_sigma, dtype=jnp.float64)
    exact_grad_mu = -(mu - target_mean) * inv_var_t

    def _logp(z: jax.Array) -> jax.Array:
        return -0.5 * ((z - target_mean) ** 2) * inv_var_t

    def _logq(z: jax.Array, m: jax.Array, ls: jax.Array) -> jax.Array:
        s = jnp.exp(ls)
        return -ls - 0.5 * ((z - m) / s) ** 2

    def _trial(k: jax.Array) -> tuple[jax.Array, jax.Array]:
        eps = jr.normal(k, shape=(n_mc,), dtype=jnp.float64)
        s = jnp.exp(ls_arr)

        def _elbo_path(m: jax.Array) -> jax.Array:
            z = m + s * eps
            return jnp.mean(_logp(z) - _logq(z, m, ls_arr))

        g_path = jax.grad(_elbo_path)(mu_arr)

        z_sg = jax.lax.stop_gradient(mu_arr + s * eps)
        learning_sig = jax.lax.stop_gradient(_logp(z_sg) - _logq(z_sg, mu_arr, ls_arr))

        def _score_obj(m: jax.Array) -> jax.Array:
            return jnp.mean(_logq(z_sg, m, ls_arr) * learning_sig)

        g_score = jax.grad(_score_obj)(mu_arr)
        return g_path, g_score

    gp_all, gs_all = jax.vmap(_trial)(jr.split(key, n_trials))
    var_path = float(jnp.var(gp_all))
    var_score = float(jnp.var(gs_all))

    # Run a fast NumPyro SVI fit recovering N(2.0, 0.5)
    def _model() -> None:
        numpyro.sample("z", dist.Normal(target_mean, target_sd))

    def _guide() -> None:
        m = numpyro.param("mu", jnp.asarray(0.0, dtype=jnp.float64))
        s = numpyro.param("sigma", jnp.asarray(1.0, dtype=jnp.float64), constraint=dist.constraints.positive)
        numpyro.sample("z", dist.Normal(m, s))

    svi = SVI(_model, _guide, NpAdam(0.05), loss=Trace_ELBO())
    svi_res = svi.run(jr.fold_in(key, 99), 200, progress_bar=False)
    return {
        "exact_grad_mu": exact_grad_mu,
        "mean_pathwise_grad": float(jnp.mean(gp_all)),
        "mean_score_grad": float(jnp.mean(gs_all)),
        "var_pathwise": var_path,
        "var_score": var_score,
        "variance_reduction_factor": var_score / max(var_path, 1e-18),
        "svi_mu": float(svi_res.params["mu"]),
        "svi_sigma": float(svi_res.params["sigma"]),
    }


def run_tempered_smc_1d(
    key: jax.Array,
    log_lik_fn: Callable[[jax.Array], jax.Array],
    prior_sampler: Callable[[jax.Array, int], jax.Array],
    *,
    n_particles: int = 400,
    n_temps: int = 8,
    rw_scale: float = 0.25,
) -> dict[str, Any]:
    """Lightweight pure-JAX tempered SMC sampler with systematic-style resampling and RWM rejuvenation."""
    k_init, k_loop = jr.split(key, 2)
    particles = jnp.asarray(prior_sampler(k_init, n_particles), dtype=jnp.float64)
    temps = jnp.linspace(0.0, 1.0, n_temps + 1, dtype=jnp.float64)
    step_keys = jr.split(k_loop, n_temps)

    for i in range(n_temps):
        db = temps[i + 1] - temps[i]
        ll = jax.vmap(log_lik_fn)(particles)
        log_w = db * ll
        log_w = log_w - jax.scipy.special.logsumexp(log_w)
        w = jnp.exp(log_w)
        k_res, k_prop, k_acc = jr.split(step_keys[i], 3)
        idx = jr.choice(k_res, n_particles, shape=(n_particles,), p=w)
        p_res = particles[idx]
        # One random-walk Metropolis rejuvenation step targeting tempered log-lik
        prop = p_res + rw_scale * jr.normal(k_prop, shape=p_res.shape, dtype=jnp.float64)
        log_acc = temps[i + 1] * (jax.vmap(log_lik_fn)(prop) - jax.vmap(log_lik_fn)(p_res)) - 0.5 * (prop**2 - p_res**2)
        u = jnp.log(jnp.maximum(jr.uniform(k_acc, shape=p_res.shape, dtype=jnp.float64), 1e-12))
        particles = jnp.where(u < log_acc, prop, p_res)

    return {"particles": np.asarray(particles), "mean": float(jnp.mean(particles)), "std": float(jnp.std(particles))}


def run_hierarchical_sbc_benchmark(
    key: jax.Array,
    *,
    n_sbc: int = 120,
    n_posterior: int = 99,
) -> dict[str, Any]:
    """Compare analytic conjugate Normal-Normal posterior SBC against Equinox NPE SBC."""
    obs_sd = 0.5
    k_p, k_y, k_d, k_npe = jr.split(key, 4)
    thetas = jr.normal(k_p, (n_sbc,), dtype=jnp.float64)
    ys = thetas + obs_sd * jr.normal(k_y, (n_sbc,), dtype=jnp.float64)
    # Exact conjugate posterior: theta | y ~ N(0.8 * y, 0.2)
    post_sd = np.sqrt(0.2)
    draw_keys = jr.split(k_d, n_sbc)
    ranks_exact = []
    cov90_exact = 0.0
    for i in range(n_sbc):
        mu_i = 0.8 * float(ys[i])
        draws = mu_i + post_sd * np.asarray(jr.normal(draw_keys[i], (n_posterior,), dtype=jnp.float64))
        ranks_exact.append(int(np.sum(draws < float(thetas[i]))))
        lo, hi = np.quantile(draws, [0.05, 0.95])
        cov90_exact += float(lo <= float(thetas[i]) <= hi)
    cov90_exact /= float(n_sbc)
    exact_stats = sbc_rank_uniformity_pvalue(np.asarray(ranks_exact), max_rank=n_posterior, num_bins=10)

    # Also validate Equinox NPE via Track 3 bridge
    def _prior(k: jax.Array, n: int) -> jax.Array:
        return jr.normal(k, (n, 1), dtype=jnp.float64)

    def _sim(k: jax.Array, th: jax.Array) -> jax.Array:
        return th + obs_sd * jr.normal(k, (1,), dtype=jnp.float64)

    npe_bundle = run_prewrapped_sbi(
        _prior,
        _sim,
        jnp.asarray([0.5], dtype=jnp.float64),
        SbiHarnessConfig(num_simulations=1500, num_posterior_samples=400, seed=7, method="npe", num_epochs=200),
    )
    npe_sbc = run_sbc_calibration(
        npe_bundle,
        _prior,
        _sim,
        n_sbc=n_sbc,
        n_posterior=n_posterior,
        seed=int(jax.random.key_data(k_npe)[0]),
    )
    return {
        "exact_ranks": np.asarray(ranks_exact),
        "exact_ks_pvalue": exact_stats["ks_pvalue"],
        "exact_coverage_90": cov90_exact,
        "npe_ranks": npe_sbc["ranks"][:, 0],
        "npe_ks_pvalue": npe_sbc["uniformity"]["sigma"]["ks_pvalue"],
        "npe_coverage_90": float(npe_sbc["coverage_90"][0]),
    }
