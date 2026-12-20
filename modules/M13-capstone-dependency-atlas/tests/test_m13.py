"""Automated verification suite for M13: Capstone B — Dependency Atlas & Criticality Monograph."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import jax

from dpp_core.prng import make_key

jax.config.update("jax_enable_x64", True)

MOD_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = MOD_DIR.parents[1]
STARTER_PATH = MOD_DIR / "labs" / "starter" / "lab_stub.py"


def _load_target() -> Any:
    if os.environ.get("DPP_GRADE_STARTER") == "1":
        spec = importlib.util.spec_from_file_location("m13_starter_under_test", STARTER_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["m13_starter_under_test"] = mod
        spec.loader.exec_module(mod)
        return mod
    from dpp_core import atlas

    return atlas


TARGET = _load_target()


def test_reproducible_atlas_checksums() -> None:
    """Two independent executions with identical typed PRNG key yield bit-identical atlas_sha256."""
    a1 = TARGET.build_dependency_atlas(make_key(2026), h_grid=(0.55, 0.75), alpha_grid=(1.3, 2.0), n_len=1024)
    a2 = TARGET.build_dependency_atlas(make_key(2026), h_grid=(0.55, 0.75), alpha_grid=(1.3, 2.0), n_len=1024)
    assert a1["atlas_sha256"] == a2["atlas_sha256"]
    assert len(a1["atlas_sha256"]) == 64


def test_blind_synthetic_recovery_audit() -> None:
    """Label-free 6-regime blind audit achieves >= 5/6 accuracy and rejects heavy-tail mimicry."""
    res = TARGET.run_blind_synthetic_recovery_audit(make_key(314))
    assert res["n_total"] == 6
    assert res["n_correct"] >= 5, f"Blind audit too low ({res['n_correct']}/6): {res['records']}"
    assert res["mimicry_rejected"] is True, f"Heavy-tail mimicry not flagged: {res['records'][1]}"


def test_full_ci_pass() -> None:
    """End-to-end applied_practitioner_diagnostics OB 3.0 credential validates cleanly against dag.json."""
    cert = TARGET.verify_diagnostics_track_certificate(REPO_ROOT / "curriculum" / "dag.json")
    assert cert["tier_id"] == "applied_practitioner_diagnostics"
    assert cert["required_modules"] == ["M0", "M1", "M3", "M5", "M9", "M10", "M11", "M13"]
    assert cert["sha256_match"] is True
