"""Automated verification tests for M6: Probabilistic Programming & SBI."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr

jax.config.update("jax_enable_x64", True)

MODULE_DIR = Path(__file__).resolve().parents[1]


def _load_backend():
    if os.environ.get("DPP_GRADE_STARTER") == "1":
        path = MODULE_DIR / "labs" / "starter" / "lab_stub.py"
        spec = importlib.util.spec_from_file_location("m06_starter", path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    from dpp_core.inference import ppl_benchmarks

    return ppl_benchmarks


def test_heavy_tail_ergodicity_diagnostic() -> None:
    mod = _load_backend()
    res = mod.diagnose_hmc_heavy_tail_ergodicity(jr.key(11), n_samples=500, n_warmup=250)
    assert res["cauchy"]["max_abs"] > res["gaussian"]["max_abs"]
    assert res["tail_excursion_ratio"] > 1.5
    assert res["gaussian"]["step_size"] > 0.0 and res["cauchy"]["step_size"] > 0.0


def test_elbo_gradient_estimator_check() -> None:
    mod = _load_backend()
    res = mod.compare_pathwise_vs_score_elbo_grad(jr.key(22), mu=0.5, log_sigma=-0.2, n_mc=512, n_trials=24)
    assert abs(res["mean_pathwise_grad"] - res["exact_grad_mu"]) < 0.25
    assert res["var_pathwise"] < res["var_score"]
    assert abs(res["svi_mu"] - 2.0) < 0.15
    assert abs(res["svi_sigma"] - 0.5) < 0.15


def test_sbc_uniformity_check() -> None:
    mod = _load_backend()
    res = mod.run_hierarchical_sbc_benchmark(jr.key(33), n_sbc=120, n_posterior=99)
    assert res["exact_ks_pvalue"] > 0.05
    assert 0.80 <= res["exact_coverage_90"] <= 0.98
    assert res["npe_ks_pvalue"] > 0.01
    assert 0.78 <= res["npe_coverage_90"] <= 0.99

    smc = mod.run_tempered_smc_1d(
        jr.key(44),
        lambda th: -0.5 * ((jnp.asarray(1.5, dtype=jnp.float64) - th) / 0.5) ** 2,
        lambda k, n: jr.normal(k, (n,), dtype=jnp.float64),
        n_particles=400,
        n_temps=8,
    )
    assert abs(smc["mean"] - 1.2) < 0.12
    assert abs(smc["std"] - 0.4472135955) < 0.12
