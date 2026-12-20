"""Automated verification suite for M12: Capstone A — Neural Dynamics Engine."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import jax
import jax.random as jr

jax.config.update("jax_enable_x64", True)

MODULE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = MODULE_DIR.parents[1]


def _load_backend():
    if os.environ.get("DPP_GRADE_STARTER") == "1":
        path = MODULE_DIR / "labs" / "starter" / "lab_stub.py"
        spec = importlib.util.spec_from_file_location("m12_starter", path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    from dpp_core import engine

    return engine


def test_gradient_and_stability_suite() -> None:
    mod = _load_backend()
    res = mod.run_gradient_and_stability_suite(jr.key(1201))
    assert res["all_passed"] is True, f"Suite failed: {res}"
    assert res["m2_ift_abs_err"] < 1e-9
    assert res["m4_euler_err"] > 1e3 and res["m4_kvaerno3_err"] < 1e-4
    assert res["m7_fft_direct_err"] < 1e-11 and res["m7_vjp_beta_err"] < 1e-6
    assert res["m7_order_graded"] > res["m7_order_uniform"] + 0.5
    assert res["m8_girsanov_blocked"] is True and res["m8_ecf_grad_finite"] is True


def test_reproducible_paper_figures() -> None:
    mod = _load_backend()
    r1 = mod.generate_reproducible_paper_figures(jr.key(2026))
    r2 = mod.generate_reproducible_paper_figures(jr.key(2026))
    assert len(r1["figures_sha256"]) == 64
    assert r1["figures_sha256"] == r2["figures_sha256"]


def test_full_ci_pass() -> None:
    mod = _load_backend()
    certs = mod.verify_sciml_and_fellow_certificates(REPO_ROOT / "curriculum" / "dag.json")
    for tier_id in ("foundations_micro", "applied_practitioner_sciml", "research_fellow"):
        assert certs[tier_id]["eligible"] is True
        assert certs[tier_id]["sha256_match"] is True
    assert "dual_capstone" in certs["research_fellow"]["earned_endorsements"]
