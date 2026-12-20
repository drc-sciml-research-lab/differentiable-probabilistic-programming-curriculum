"""Automated verification suite for M10: Statistical Physics, Criticality & Neural Dynamics."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import jax
import numpy as np

from dpp_core.prng import make_key
from dpp_core.processes import sample_alpha_stable
from dpp_core.simulators.phantom_brain_wrapper import PhantomBrainParams, simulate_phantom_brain

jax.config.update("jax_enable_x64", True)

MOD_DIR = Path(__file__).resolve().parents[1]
STARTER_PATH = MOD_DIR / "labs" / "starter" / "lab_stub.py"


def _load_target() -> Any:
    if os.environ.get("DPP_GRADE_STARTER") == "1":
        spec = importlib.util.spec_from_file_location("m10_starter_under_test", STARTER_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["m10_starter_under_test"] = mod
        spec.loader.exec_module(mod)
        return mod
    from dpp_core.simulators import phantom_brain_wrapper

    return phantom_brain_wrapper


TARGET = _load_target()


def test_branching_critical_point_sanity() -> None:
    """Near-critical sigma=0.95 yields higher mean activity and larger MR branching ratio than sigma=0.50."""
    sim_sub = simulate_phantom_brain(
        make_key(1), 8000, PhantomBrainParams(sigma=0.50, beta=1.0, alpha=2.0, drive_rate=2.0, subsampling_frac=1.0)
    )
    sim_crit = simulate_phantom_brain(
        make_key(2), 8000, PhantomBrainParams(sigma=0.95, beta=1.0, alpha=2.0, drive_rate=2.0, subsampling_frac=1.0)
    )
    assert float(np.mean(np.asarray(sim_crit["true_activity"]))) > 4.0 * float(
        np.mean(np.asarray(sim_sub["true_activity"]))
    )
    mr_sub = TARGET.estimate_branching_naive_and_mr(sim_sub["true_activity"], max_lag=12)
    mr_crit = TARGET.estimate_branching_naive_and_mr(sim_crit["true_activity"], max_lag=12)
    assert abs(mr_sub["sigma_mr"] - 0.50) < 0.08
    assert abs(mr_crit["sigma_mr"] - 0.95) < 0.06


def test_csn_null_rejection_test() -> None:
    """CSN Vuong LLR rejects exponential as power-law, favors Pareto(tau=1.6), and flags heavy-tail mimicry."""
    rng = np.random.default_rng(7)
    exp_s = rng.exponential(scale=5.0, size=2000) + 1.0
    pl_s = (1.0 - rng.uniform(0.0, 1.0, size=2000)) ** (-1.0 / 0.6)

    c_exp = TARGET.csn_powerlaw_audit(exp_s, x_min=1.0)
    c_pl = TARGET.csn_powerlaw_audit(pl_s, x_min=1.0)
    assert c_exp["llr_vs_exp"] < -50.0 and c_exp["p_vs_exp"] < 1e-6
    assert abs(c_pl["tau_hat"] - 1.6) < 0.06
    assert c_pl["llr_vs_exp"] > 50.0 and c_pl["prefers_powerlaw_over_exp"] == 1.0

    mimic = np.asarray(sample_alpha_stable(make_key(99), (4096,), alpha=1.3, beta=0.0, scale=1.0))
    audit = TARGET.criticality_mimicry_audit(make_key(100), mimic)
    assert audit["is_heavy_tail_mimic"] is True and audit["label"] == "heavy_tail_mimicry"


def test_subsampling_bias_reproduction() -> None:
    """Binomial subsampling p_obs=0.05 collapses naive lag-1 while MR recovers true sigma=0.95."""
    sim = simulate_phantom_brain(
        make_key(42), 15000, PhantomBrainParams(sigma=0.95, beta=1.0, alpha=2.0, drive_rate=2.0, subsampling_frac=0.05)
    )
    res = TARGET.estimate_branching_naive_and_mr(sim["observed_activity"], max_lag=15)
    assert res["sigma_naive"] < 0.72, f"Expected severe naive downward bias, got {res['sigma_naive']}"
    assert abs(res["sigma_mr"] - 0.95) < 0.08, f"MR failed to recover 0.95: got {res['sigma_mr']}"
    assert res["sigma_mr"] - res["sigma_naive"] > 0.20
