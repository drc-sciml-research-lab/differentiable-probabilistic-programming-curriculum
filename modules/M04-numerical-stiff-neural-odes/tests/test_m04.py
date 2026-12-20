"""Automated verification suite for M4: Numerical Analysis, Stiff Solvers & Differentiable ODEs."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

MOD_DIR = Path(__file__).resolve().parents[1]
STARTER_PATH = MOD_DIR / "labs" / "starter" / "lab_stub.py"


def _load_target() -> Any:
    if os.environ.get("DPP_GRADE_STARTER") == "1":
        spec = importlib.util.spec_from_file_location("m04_starter_under_test", STARTER_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["m04_starter_under_test"] = mod
        spec.loader.exec_module(mod)
        return mod
    from dpp_core import stiff_odes

    return stiff_odes


TARGET = _load_target()


def test_stiff_stability_regime() -> None:
    """Explicit Euler blows up on Prothero-Robinson (lam=100, dt=0.05) while Kvaerno3 stays accurate."""
    res = TARGET.compare_explicit_vs_implicit_stiff(stiffness=100.0, dt=0.05, t1=1.0)
    assert res["max_err_euler"] > 10.0, f"Expected Euler blowup, got {res['max_err_euler']}"
    assert res["max_err_kvaerno3"] < 1e-2, f"Expected Kvaerno3 accuracy, got {res['max_err_kvaerno3']}"


def test_convergence_order_verification() -> None:
    """Empirical global convergence orders match Euler (~1), Heun (~2), and Kvaerno3 (~3)."""
    for name, expected in (("euler", 1.0), ("heun", 2.0), ("kvaerno3", 3.0)):
        res = TARGET.measure_solver_convergence_order(name)
        assert abs(res["order"] - expected) < 0.2, f"{name} order={res['order']} vs expected {expected}"


def test_adjoint_gradient_bias_bound() -> None:
    """RecursiveCheckpointAdjoint & ImplicitAdjoint stay accurate while BacksolveAdjoint is evaluated."""
    res = TARGET.compare_diffrax_adjoints(theta=1.2, stiffness=30.0, t1=1.0)
    assert res["bias_recursive"] < 1e-4, f"RecursiveCheckpointAdjoint bias too large: {res['bias_recursive']}"
    assert res["bias_implicit"] < 1e-4, f"ImplicitAdjoint bias too large: {res['bias_implicit']}"
    assert res["bias_backsolve"] >= 0.0
