"""Neural SDEs, Levy-SDEs, Caputo fNODEs, Girsanov guard, and ECF/FLOM losses for M8."""

from __future__ import annotations

from typing import Any

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

from dpp_core.fractional import caputo_l1_solve, make_graded_mesh
from dpp_core.processes import sample_alpha_stable


def _work_dtype() -> jnp.dtype[Any]:
    return jnp.float64 if jax.config.jax_enable_x64 else jnp.float32


def euler_maruyama_order_study(
    key: jax.Array,
    *,
    mu: float = 1.0,
    sigma: float = 0.7,
    s0: float = 1.0,
    t1: float = 1.0,
    n_paths: int = 8192,
) -> dict[str, Any]:
    """Measure Euler-Maruyama strong (L^2 ~ 0.5) and weak (~ 1.0) convergence on coupled GBM paths."""
    dtype = _work_dtype()
    ns = (16, 32, 64, 128)
    n_fine = 256
    dt_fine = t1 / n_fine
    half = max(1, n_paths // 2)
    dw_half = jnp.sqrt(dt_fine) * jr.normal(key, shape=(half, n_fine), dtype=dtype)
    dw_fine = jnp.concatenate([dw_half, -dw_half], axis=0)
    w_t1 = jnp.sum(dw_fine, axis=1)
    s_exact = s0 * jnp.exp((mu - 0.5 * sigma * sigma) * t1 + sigma * w_t1)

    dts: list[float] = []
    strong_errs: list[float] = []
    weak_errs: list[float] = []
    for n_steps in ns:
        ratio = n_fine // n_steps
        dt = t1 / n_steps
        dw_coarse = jnp.sum(dw_fine.reshape(dw_fine.shape[0], n_steps, ratio), axis=2)

        def _em_step(s: jax.Array, dw: jax.Array, dt_val: float = dt) -> tuple[jax.Array, None]:
            return s + mu * s * dt_val + sigma * s * dw, None

        s_init = jnp.full((dw_fine.shape[0],), s0, dtype=dtype)
        s_final, _ = jax.lax.scan(_em_step, s_init, dw_coarse.T)
        dts.append(dt)
        strong_errs.append(float(jnp.sqrt(jnp.mean((s_final - s_exact) ** 2))))
        weak_errs.append(float(jnp.abs(jnp.mean(s_final - s_exact))))

    log_dts = np.log(np.asarray(dts, dtype=np.float64))
    strong_order = float(np.polyfit(log_dts, np.log(strong_errs), 1)[0])
    weak_order = float(np.polyfit(log_dts, np.log(weak_errs), 1)[0])
    return {
        "dts": np.asarray(dts, dtype=np.float64),
        "strong_errors": np.asarray(strong_errs, dtype=np.float64),
        "weak_errors": np.asarray(weak_errs, dtype=np.float64),
        "strong_order": strong_order,
        "weak_order": weak_order,
    }


def jump_girsanov_guard(*, alpha: float, has_jumps: bool = False) -> None:
    """Reject Brownian Girsanov / Gaussian path-space KL objectives on heavy-tailed jump SDEs."""
    if has_jumps or alpha < 2.0:
        raise ValueError(
            f"Brownian Girsanov path-space KL is invalid for jump-driven or alpha-stable dynamics "
            f"(got alpha={alpha}, has_jumps={has_jumps}). Jump measures are not equivalent to Wiener "
            "measure; use ECF/FLOM or characteristic-function losses instead."
        )


def ecf_flom_loss(
    pred_samples: jax.Array,
    target_samples: jax.Array,
    *,
    p: float = 0.6,
    eps: float = 1e-4,
    n_freqs: int = 16,
) -> jax.Array:
    """Differentiable empirical characteristic function (ECF) + smoothed FLOM loss for alpha < 2."""
    dtype = _work_dtype()
    pred = jnp.asarray(pred_samples, dtype=dtype).reshape(-1)
    targ = jnp.asarray(target_samples, dtype=dtype).reshape(-1)
    freqs = jnp.linspace(0.25, 2.5, n_freqs, dtype=dtype)[:, None]
    p_cos = jnp.mean(jnp.cos(freqs * pred[None, :]), axis=1)
    p_sin = jnp.mean(jnp.sin(freqs * pred[None, :]), axis=1)
    t_cos = jnp.mean(jnp.cos(freqs * targ[None, :]), axis=1)
    t_sin = jnp.mean(jnp.sin(freqs * targ[None, :]), axis=1)
    ecf_term = jnp.mean((p_cos - t_cos) ** 2 + (p_sin - t_sin) ** 2)

    flom_pred = jnp.mean((pred * pred + eps * eps) ** (0.5 * p))
    flom_targ = jnp.mean((targ * targ + eps * eps) ** (0.5 * p))
    flom_term = ((flom_pred - flom_targ) / (flom_targ + eps)) ** 2
    return ecf_term + 0.25 * flom_term


class NeuralSDE(eqx.Module):
    """1D Brownian Neural SDE solved with Diffrax VirtualBrownianTree + Euler."""

    drift_w: jax.Array
    drift_b: jax.Array
    diff_raw: jax.Array

    def __init__(self, key: jax.Array, init_diff: float = -0.7) -> None:
        dtype = _work_dtype()
        k1, k2 = jr.split(key, 2)
        self.drift_w = 0.2 * jr.normal(k1, (1,), dtype=dtype)
        self.drift_b = 0.05 * jr.normal(k2, (1,), dtype=dtype)
        self.diff_raw = jnp.asarray(init_diff, dtype=dtype)

    def sample_path(
        self,
        key: jax.Array,
        y0: float = 0.0,
        *,
        t0: float = 0.0,
        t1: float = 1.0,
        n_steps: int = 32,
    ) -> jax.Array:
        dtype = _work_dtype()
        dt = (t1 - t0) / n_steps
        ts = jnp.linspace(t0, t1, n_steps + 1, dtype=dtype)
        bm = dfx.VirtualBrownianTree(t0, t1, tol=dt * 0.5, shape=(), key=key)
        drift = lambda t, y, args: self.drift_w[0] * jnp.tanh(y) + self.drift_b[0]  # noqa: E731
        diff = lambda t, y, args: jax.nn.softplus(self.diff_raw) + 0.05  # noqa: E731
        terms = dfx.MultiTerm(dfx.ODETerm(drift), dfx.ControlTerm(diff, bm))
        sol = dfx.diffeqsolve(
            terms,
            dfx.Euler(),
            t0=t0,
            t1=t1,
            dt0=dt,
            y0=jnp.asarray(y0, dtype=dtype),
            saveat=dfx.SaveAt(ts=ts),
        )
        return sol.ys


class LevyNeuralSDE(eqx.Module):
    """1D alpha-stable Levy-driven Neural SDE using Nolan S^0 jumps scaled by dt^(1/alpha)."""

    drift_w: jax.Array
    drift_b: jax.Array
    scale_raw: jax.Array
    alpha: float = eqx.field(static=True)

    def __init__(self, key: jax.Array, *, alpha: float = 1.45, init_scale_raw: float = -0.8) -> None:
        dtype = _work_dtype()
        k1, k2 = jr.split(key, 2)
        self.drift_w = 0.2 * jr.normal(k1, (1,), dtype=dtype)
        self.drift_b = 0.05 * jr.normal(k2, (1,), dtype=dtype)
        self.scale_raw = jnp.asarray(init_scale_raw, dtype=dtype)
        self.alpha = float(alpha)

    def sample_path(self, key: jax.Array, y0: float = 0.0, *, t1: float = 1.0, n_steps: int = 32) -> jax.Array:
        dtype = _work_dtype()
        dt = t1 / n_steps
        jump_scale = (jax.nn.softplus(self.scale_raw) + 0.05) * (dt ** (1.0 / self.alpha))
        keys = jr.split(key, n_steps)

        def _step(y: jax.Array, k: jax.Array) -> tuple[jax.Array, jax.Array]:
            d_levy = sample_alpha_stable(k, shape=(), alpha=self.alpha, beta=0.0, scale=1.0, loc=0.0)
            y_next = y + (self.drift_w[0] * jnp.tanh(y) + self.drift_b[0]) * dt + jump_scale * d_levy
            return y_next, y_next

        y_init = jnp.asarray(y0, dtype=dtype)
        _, tail = jax.lax.scan(_step, y_init, keys)
        return jnp.concatenate([y_init[None], tail])


class CaputoFNODE(eqx.Module):
    """1D fractional Neural ODE solved with graded-mesh Caputo L1 scheme."""

    net_w1: jax.Array
    net_b1: jax.Array
    net_w2: jax.Array
    lam_raw: jax.Array
    beta: float = eqx.field(static=True)

    def __init__(self, key: jax.Array, *, beta: float = 0.6, hidden: int = 8) -> None:
        dtype = _work_dtype()
        k1, k2, k3 = jr.split(key, 3)
        self.net_w1 = 0.3 * jr.normal(k1, (hidden,), dtype=dtype)
        self.net_b1 = jnp.zeros((hidden,), dtype=dtype)
        self.net_w2 = 0.3 * jr.normal(k2, (hidden,), dtype=dtype)
        self.lam_raw = jnp.asarray(0.2, dtype=dtype)
        self.beta = float(beta)
        _ = k3

    def solve(self, *, u0: float = 0.0, t1: float = 1.0, n_steps: int = 32) -> tuple[jax.Array, jax.Array]:
        r_opt = (2.0 - self.beta) / self.beta
        ts = make_graded_mesh(n_steps, t1=t1, r=r_opt)

        def _rhs(t: jax.Array) -> jax.Array:
            h = jnp.tanh(t[:, None] * self.net_w1[None, :] + self.net_b1[None, :])
            return h @ self.net_w2

        lam = jax.nn.softplus(self.lam_raw)
        us = caputo_l1_solve(self.beta, float(jax.lax.stop_gradient(lam)), u0, _rhs, ts)
        return ts, us


def run_anomalous_diffusion_ablation(key: jax.Array, *, n_samples: int = 96, n_steps: int = 30) -> dict[str, Any]:
    """Compare NeuralSDE, LevyNeuralSDE, and CaputoFNODE on heavy-tailed anomalous diffusion via ECF/FLOM."""
    dtype = _work_dtype()
    k_data, k_sde, k_levy, k_fnode, k_eval = jr.split(key, 5)
    alpha_true = 1.45
    target = 0.35 + sample_alpha_stable(k_data, (n_samples,), alpha=alpha_true, beta=0.0, scale=0.45, loc=0.0)

    nsde = NeuralSDE(k_sde, init_diff=-0.4)
    lsde = LevyNeuralSDE(k_levy, alpha=alpha_true, init_scale_raw=-0.6)
    fnode = CaputoFNODE(k_fnode, beta=0.6)

    eval_keys = jr.split(k_eval, n_samples)

    # Fit Brownian NeuralSDE and LevyNeuralSDE terminal distributions with ECF+FLOM.
    def _loss_nsde(m: NeuralSDE) -> jax.Array:
        ys = jax.vmap(lambda kk: m.sample_path(kk, 0.0, t1=1.0, n_steps=16)[-1])(eval_keys)
        return ecf_flom_loss(ys, target)

    def _loss_lsde(m: LevyNeuralSDE) -> jax.Array:
        ys = jax.vmap(lambda kk: m.sample_path(kk, 0.0, t1=1.0, n_steps=16)[-1])(eval_keys)
        return ecf_flom_loss(ys, target)

    opt = optax.adam(0.08)
    s_nsde = opt.init(eqx.filter(nsde, eqx.is_array))
    s_lsde = opt.init(eqx.filter(lsde, eqx.is_array))

    @eqx.filter_jit
    def _step_n(m: NeuralSDE, st: Any) -> tuple[NeuralSDE, Any, jax.Array]:
        val, g = eqx.filter_value_and_grad(_loss_nsde)(m)
        upd, nxt = opt.update(g, st, eqx.filter(m, eqx.is_array))
        return eqx.apply_updates(m, upd), nxt, val

    @eqx.filter_jit
    def _step_l(m: LevyNeuralSDE, st: Any) -> tuple[LevyNeuralSDE, Any, jax.Array]:
        val, g = eqx.filter_value_and_grad(_loss_lsde)(m)
        upd, nxt = opt.update(g, st, eqx.filter(m, eqx.is_array))
        return eqx.apply_updates(m, upd), nxt, val

    for _ in range(n_steps):
        nsde, s_nsde, loss_n = _step_n(nsde, s_nsde)
        lsde, s_lsde, loss_l = _step_l(lsde, s_lsde)

    ts_f, us_f = fnode.solve(u0=0.0, t1=1.0, n_steps=24)
    # Deterministic fNODE predicts only a Dirac delta at u(1), so ECF/FLOM exposes missing jump stochasticity.
    loss_f = ecf_flom_loss(jnp.full((n_samples,), us_f[-1], dtype=dtype), target)

    girsanov_blocked = False
    try:
        jump_girsanov_guard(alpha=alpha_true, has_jumps=True)
    except ValueError:
        girsanov_blocked = True

    preds_n = jax.vmap(lambda kk: nsde.sample_path(kk, 0.0, t1=1.0, n_steps=16)[-1])(eval_keys)
    preds_l = jax.vmap(lambda kk: lsde.sample_path(kk, 0.0, t1=1.0, n_steps=16)[-1])(eval_keys)
    return {
        "target_samples": np.asarray(target),
        "neural_sde_samples": np.asarray(preds_n),
        "levy_sde_samples": np.asarray(preds_l),
        "fnode_ts": np.asarray(ts_f),
        "fnode_us": np.asarray(us_f),
        "loss_neural_sde": float(loss_n),
        "loss_levy_sde": float(loss_l),
        "loss_caputo_fnode": float(loss_f),
        "girsanov_blocked": girsanov_blocked,
        "alpha_true": alpha_true,
    }
