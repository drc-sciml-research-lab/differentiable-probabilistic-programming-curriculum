"""Unwaived full_research track integration, determinism, and negative-control tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import jax
import jax.random as jr

from dpp_cert.gate_evaluator import evaluate_tier, load_dag_json
from dpp_cert.interfaces import ModuleCompletion
from dpp_core.research_track import (
    edge_m5_to_m6_m7,
    edge_m6_m10_to_m11,
    edge_m8_to_m10,
    run_dual_capstone_fellowship_audit,
)

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
DAG_JSON = REPO_ROOT / "curriculum" / "dag.json"


def _pass_all(ids: list[str]) -> dict[str, ModuleCompletion]:
    return {
        mid: ModuleCompletion(
            module_id=mid,
            mcq_score=0.95,
            rubric_score=0.91,
            tests_passed=True,
            artifact_sha256="d" * 64,
        )
        for mid in ids
    }


def test_dpp_core_init_remains_jax_free() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, dpp_core; assert 'jax' not in sys.modules, 'jax imported by dpp_core.__init__'"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"


def test_unwaived_edge_m5_to_m6_m7() -> None:
    res = edge_m5_to_m6_m7(jr.key(506))
    assert res["edge_passed"] is True, f"M5->M6/M7 failed: {res}"
    assert res["gl_vjp_finite"] is True
    assert res["nuts_tail_excursion_ratio"] > 1.5


def test_unwaived_edge_m8_to_m10() -> None:
    res = edge_m8_to_m10(jr.key(810))
    assert res["edge_passed"] is True, f"M8->M10 failed: {res}"
    assert res["levy_label"] == "heavy_tail_mimicry" and res["levy_is_mimic"] is True
    assert res["branch_label"] == "critical_branching" and res["branch_is_mimic"] is False


def test_unwaived_edge_m6_m10_to_m11() -> None:
    res = edge_m6_m10_to_m11(jr.key(611))
    assert res["edge_passed"] is True, f"M6+M10->M11 failed: {res}"
    assert res["ridge_collapse_ratio"] > 3.0
    assert all(pv > 0.01 for pv in res["sbc_ks_pvalues"].values())


def test_dual_capstone_fellowship_audit_and_determinism() -> None:
    r1 = run_dual_capstone_fellowship_audit(jr.key(2026), DAG_JSON)
    r2 = run_dual_capstone_fellowship_audit(jr.key(2026), DAG_JSON)
    assert r1["all_passed"] is True, f"Fellowship audit failed: {r1['credential']} | {r1['edges']}"
    assert len(r1["fellowship_sha256"]) == 64
    assert r1["fellowship_sha256"] == r2["fellowship_sha256"]
    assert r1["credential"]["eligible"] is True
    assert r1["credential"]["earned_endorsements"] == ["dual_capstone"]
    assert r1["credential"]["sha256_match"] is True
    assert set(r1["credential"]["extra_requirements_met"]) == {
        "blind_synthetic_recovery_audit",
        "negative_result_and_limitation_statement",
    }


def test_research_fellow_negative_controls() -> None:
    dag_data, _ = load_dag_json(DAG_JSON)
    extras = {"blind_synthetic_recovery_audit", "negative_result_and_limitation_statement"}
    # Omitting M13 keeps research_fellow eligible via M12, but loses dual_capstone.
    no_m13 = evaluate_tier(dag_data, "research_fellow", _pass_all([f"M{i}" for i in range(13)]), extra_requirements_met=extras)
    assert no_m13.eligible is True
    assert no_m13.earned_endorsements == ()
    # Omitting either extra requirement fails eligibility even with all 14 modules passed.
    all_14 = _pass_all([f"M{i}" for i in range(14)])
    miss_blind = evaluate_tier(dag_data, "research_fellow", all_14, extra_requirements_met={"negative_result_and_limitation_statement"})
    assert miss_blind.eligible is False and "blind_synthetic_recovery_audit" in miss_blind.missing_extra_requirements
    miss_neg = evaluate_tier(dag_data, "research_fellow", all_14, extra_requirements_met={"blind_synthetic_recovery_audit"})
    assert miss_neg.eligible is False and "negative_result_and_limitation_statement" in miss_neg.missing_extra_requirements
