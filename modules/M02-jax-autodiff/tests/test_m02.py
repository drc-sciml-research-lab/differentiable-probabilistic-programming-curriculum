"""Automated verification suite for M2: Functional-Pure Computing, JAX & Automatic Differentiation."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from dpp_core.autodiff import DampedFixedPointSolver
from dpp_core.prng import make_key, split_keys
from dpp_core.testing import complex_step_grad

jax.config.update("jax_enable_x64", True)

MOD_DIR = Path(__file__).resolve().parents[1]
STARTER_PATH = MOD_DIR / "labs" / "starter" / "lab_stub.py"


def _load_target() -> Any:
    if os.environ.get("DPP_GRADE_STARTER") == "1":
        spec = importlib.util.spec_from_file_location("m02_starter_under_test", STARTER_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["m02_starter_under_test"] = mod
        spec.loader.exec_module(mod)
        return mod
    from dpp_core import autodiff

    return autodiff


TARGET = _load_target()


def test_custom_vjp_vs_complex_step_gradcheck() -> None:
    """Custom-VJP IFT solver matches holomorphic complex-step derivative to < 1e-10 in float64."""
    solver = DampedFixedPointSolver(8, make_key(7), spectral_scale=0.55, damping=0.6, tol=1e-13)
    x = jnp.linspace(-0.4, 0.4, 8, dtype=jnp.float64)

    def _loss(a0: jax.Array) -> jax.Array:
        z = TARGET.solve_fixed_point_ift(jnp.stack([a0, 0.2]), solver.w_mat, x, damping=0.6, tol=1e-13)
        return 0.5 * jnp.sum(z * z)

    g_ift = jax.grad(_loss)(jnp.asarray(0.7, dtype=jnp.float64))
    g_cs = complex_step_grad(_loss, 0.7, h=1e-20)
    np.testing.assert_allclose(g_ift, g_cs, rtol=1e-10, atol=1e-10)


def test_jit_recompilation_count() -> None:
    """Identical shapes compile once; 4 distinct shapes trigger 4 XLA compilations."""
    fn = lambda z: jnp.sin(z) ** 2  # noqa: E731
    assert TARGET.count_jit_compilations(fn, [jnp.ones(16)] * 5) == 1
    assert TARGET.count_jit_compilations(fn, [jnp.ones(8), jnp.ones(16), jnp.ones(32), jnp.ones(64)]) == 4


def test_prng_determinism() -> None:
    """Typed split keys reproduce bit-identical solver parameters and fixed-point outputs."""
    k1 = split_keys(make_key(42), 2)
    k2 = split_keys(make_key(42), 2)
    s1 = DampedFixedPointSolver(6, k1[0])
    s2 = DampedFixedPointSolver(6, k2[0])
    np.testing.assert_array_equal(np.asarray(s1.w_mat), np.asarray(s2.w_mat))
    th = jnp.asarray([0.65, 0.1], dtype=jnp.float64)
    x = jnp.linspace(-0.3, 0.3, 6, dtype=jnp.float64)
    z1 = TARGET.solve_fixed_point_ift(th, s1.w_mat, x)
    z2 = TARGET.solve_fixed_point_ift(th, s2.w_mat, x)
    np.testing.assert_array_equal(np.asarray(z1), np.asarray(z2))
