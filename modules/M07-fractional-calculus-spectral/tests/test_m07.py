"""Automated verification suite for M7: Fractional Calculus, Memory Kernels & Spectral Methods."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

MODULE_DIR = Path(__file__).resolve().parents[1]


def _load_backend():
    if os.environ.get("DPP_GRADE_STARTER") == "1":
        path = MODULE_DIR / "labs" / "starter" / "lab_stub.py"
        spec = importlib.util.spec_from_file_location("m07_starter", path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    from dpp_core import fractional

    return fractional


def test_mittag_leffler_exact_recovery() -> None:
    mod = _load_backend()
    z = jnp.linspace(-2.5, 2.5, 11, dtype=jnp.float64)
    err_exp = float(jnp.max(jnp.abs(mod.mittag_leffler(z, 1.0, 1.0) - jnp.exp(z))))
    assert err_exp < 1e-13

    z_pos = jnp.linspace(0.0, 2.5, 11, dtype=jnp.float64)
    err_cosh = float(jnp.max(jnp.abs(mod.mittag_leffler(z_pos, 2.0, 1.0) - jnp.cosh(jnp.sqrt(z_pos)))))
    assert err_cosh < 1e-13

    assert abs(float(mod.mittag_leffler(0.0, 0.5, 1.0)) - 1.0) < 1e-15


def test_fft_vs_direct_o_n2_equivalence() -> None:
    mod = _load_backend()
    t = jnp.linspace(0.0, 1.0, 128, dtype=jnp.float64)
    dt = float(t[1] - t[0])
    y = jnp.sin(2.0 * np.pi * t) + 0.3 * t**2
    for beta in (0.3, 0.5, 0.8):
        d_dir = mod.gl_fractional_deriv_direct(y, beta, dt)
        d_fft = mod.gl_fractional_deriv_fft(y, beta, dt)
        assert float(jnp.max(jnp.abs(d_fft - d_dir))) < 1e-11


def test_custom_vjp_gradcheck() -> None:
    mod = _load_backend()
    n = 64
    t = jnp.linspace(0.0, 1.0, n, dtype=jnp.float64)
    dt = float(t[1] - t[0])
    y = jnp.cos(np.pi * t) + 0.25 * t**2
    beta = 0.6

    def _loss(yy: jax.Array, bb: float | jax.Array) -> jax.Array:
        return jnp.sum(jnp.sin(mod.gl_fractional_deriv_fft(yy, bb, dt)))

    g_y, g_b = jax.grad(_loss, argnums=(0, 1))(y, beta)
    eps = 1e-6
    fd_b = float((_loss(y, beta + eps) - _loss(y, beta - eps)) / (2.0 * eps))
    assert abs(float(g_b) - fd_b) < 1e-6

    for idx in (0, 5, 31, 63):
        e = jnp.zeros_like(y).at[idx].set(1.0)
        fd_yi = float((_loss(y + eps * e, beta) - _loss(y - eps * e, beta)) / (2.0 * eps))
        assert abs(float(g_y[idx]) - fd_yi) < 1e-6


def test_initial_singularity_order_report() -> None:
    mod = _load_backend()
    res = mod.measure_caputo_l1_orders(beta=0.5, lam=1.0, ns=(32, 64, 128, 256))
    assert abs(res["order_uniform"] - 0.5) < 0.15
    assert abs(res["order_graded"] - 1.5) < 0.20
    assert res["order_graded"] > res["order_uniform"] + 0.5
