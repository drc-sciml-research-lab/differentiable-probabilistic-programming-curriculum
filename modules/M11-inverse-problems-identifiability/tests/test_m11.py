"""Automated verification suite for M11: Inverse Problems, Identifiability & Scientific Validation."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from dpp_core.inference.prewrapped_sbi_harness import (
    SbiHarnessConfig,
    run_blind_holdout_audit,
    sample_coupled_prior,
    simulate_coupled_summary,
)
from dpp_core.prng import make_key

jax.config.update("jax_enable_x64", True)

MOD_DIR = Path(__file__).resolve().parents[1]
STARTER_PATH = MOD_DIR / "labs" / "starter" / "lab_stub.py"


def _load_target() -> Any:
    if os.environ.get("DPP_GRADE_STARTER") == "1":
        spec = importlib.util.spec_from_file_location("m11_starter_under_test", STARTER_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["m11_starter_under_test"] = mod
        spec.loader.exec_module(mod)
        return mod
    from dpp_core.inference import prewrapped_sbi_harness

    return prewrapped_sbi_harness


TARGET = _load_target()


def test_profile_likelihood_ridge_check() -> None:
    """Omitting shuffle/FLOM summaries creates a wide ridge (>3x area vs. full summaries)."""
    obs = simulate_coupled_summary(make_key(7), jnp.asarray([0.90, 0.78, 1.45], dtype=jnp.float64))
    gh = np.linspace(0.55, 0.88, 45)
    ga = np.linspace(1.25, 1.98, 45)
    r_no = TARGET.compute_profile_likelihood_ridge(obs, grid_h=gh, grid_alpha=ga, fixed_sigma=0.90, use_shuffle_summary=False)
    r_yes = TARGET.compute_profile_likelihood_ridge(obs, grid_h=gh, grid_alpha=ga, fixed_sigma=0.90, use_shuffle_summary=True)
    assert r_no["ridge_area_frac"] > 3.0 * r_yes["ridge_area_frac"], (
        f"Expected ridge collapse: no_shuffle={r_no['ridge_area_frac']}, with_shuffle={r_yes['ridge_area_frac']}"
    )


def test_sbc_coverage_gate() -> None:
    """Amortized Equinox NPE passes SBC rank-uniformity KS p > 0.01 and 90% CI coverage gate."""
    obs = simulate_coupled_summary(make_key(9), jnp.asarray([0.88, 0.76, 1.48], dtype=jnp.float64))
    bundle = TARGET.run_prewrapped_sbi(
        sample_coupled_prior,
        simulate_coupled_summary,
        obs,
        SbiHarnessConfig(num_simulations=2000, num_posterior_samples=500, seed=0, method="npe", num_epochs=250),
    )
    sbc = TARGET.run_sbc_calibration(bundle, sample_coupled_prior, simulate_coupled_summary, n_sbc=120, n_posterior=99, seed=42)
    for j, name in enumerate(("sigma", "H", "alpha")):
        ks_p = sbc["uniformity"][name]["ks_pvalue"]
        cov90 = float(sbc["coverage_90"][j])
        assert ks_p > 0.01, f"SBC KS failed for {name}: p={ks_p}"
        assert 0.78 <= cov90 <= 0.98, f"SBC 90% coverage out of bounds for {name}: {cov90}"


def test_blind_holdout_recovery() -> None:
    """Trained NPE and ABC fallback recover unseen holdout (sigma, H, alpha) accurately."""
    obs = simulate_coupled_summary(make_key(9), jnp.asarray([0.88, 0.76, 1.48], dtype=jnp.float64))
    bundle = TARGET.run_prewrapped_sbi(
        sample_coupled_prior,
        simulate_coupled_summary,
        obs,
        SbiHarnessConfig(num_simulations=2000, num_posterior_samples=500, seed=0, method="npe", num_epochs=250),
    )
    ho_th = sample_coupled_prior(make_key(900), 30)
    ho_obs = jax.vmap(simulate_coupled_summary)(jax.random.split(make_key(901), 30), ho_th)
    ho = run_blind_holdout_audit(bundle, ho_th, ho_obs, make_key(902))
    assert float(ho["mae"][0]) < 0.04, f"sigma MAE too high: {ho['mae'][0]}"
    assert float(ho["mae"][1]) < 0.05, f"H MAE too high: {ho['mae'][1]}"
    assert float(ho["mae"][2]) < 0.12, f"alpha MAE too high: {ho['mae'][2]}"

    # Quick smoke check on ABC fallback path
    abc_res = TARGET.run_prewrapped_sbi(
        sample_coupled_prior,
        simulate_coupled_summary,
        obs,
        SbiHarnessConfig(num_simulations=400, num_posterior_samples=50, seed=1, method="abc"),
    )
    assert abc_res["method"] == "abc" and abc_res["posterior_samples"].shape == (50, 3)
