"""Automated verification suite for M8: Neural SDEs, CDEs, Levy-SDEs & Fractional Neural Models."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from dpp_core.processes import sample_alpha_stable

jax.config.update("jax_enable_x64", True)

MODULE_DIR = Path(__file__).resolve().parents[1]


def _load_backend():
    if os.environ.get("DPP_GRADE_STARTER") == "1":
        path = MODULE_DIR / "labs" / "starter" / "lab_stub.py"
        spec = importlib.util.spec_from_file_location("m08_starter", path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    from dpp_core import neural_dynamics

    return neural_dynamics


def test_strong_weak_order_sanity() -> None:
    mod = _load_backend()
    res = mod.euler_maruyama_order_study(jr.key(10), n_paths=8192)
    assert 0.40 <= res["strong_order"] <= 0.68, f"Unexpected strong order: {res['strong_order']}"
    assert 0.80 <= res["weak_order"] <= 1.25, f"Unexpected weak order: {res['weak_order']}"


def test_jump_girsanov_guard() -> None:
    mod = _load_backend()
    # Continuous Gaussian Wiener case passes silently.
    mod.jump_girsanov_guard(alpha=2.0, has_jumps=False)
    with pytest.raises(ValueError, match="Girsanov"):
        mod.jump_girsanov_guard(alpha=1.5, has_jumps=False)
    with pytest.raises(ValueError, match="Girsanov"):
        mod.jump_girsanov_guard(alpha=2.0, has_jumps=True)


def test_ecf_flom_loss_finite_grad_alpha_lt_2() -> None:
    mod = _load_backend()
    k1, k2, k3 = jr.split(jr.key(20), 3)
    pred = sample_alpha_stable(k1, (128,), alpha=1.3, scale=0.5)
    targ = sample_alpha_stable(k2, (128,), alpha=1.3, scale=0.7)
    loss_val = mod.ecf_flom_loss(pred, targ, p=0.6)
    grad_val = jax.grad(lambda x: mod.ecf_flom_loss(x, targ, p=0.6))(pred)
    assert jnp.isfinite(loss_val)
    assert bool(jnp.all(jnp.isfinite(grad_val)))

    abl = mod.run_anomalous_diffusion_ablation(k3, n_samples=64, n_steps=10)
    assert abl["girsanov_blocked"] is True
    assert abl["loss_levy_sde"] >= 0.0 and abl["loss_neural_sde"] >= 0.0
