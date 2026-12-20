"""Tests for src/dpp_cert/ (Open Badges 3.0 / W3C VC 2.0, SHA-256 manifest, ReportLab PDF)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from jsonschema import Draft202012Validator
from pypdf import PdfReader

from dpp_cert.gate_evaluator import evaluate_tier, load_dag_json
from dpp_cert.interfaces import LearnerProfile, ModuleCompletion
from dpp_cert.local_hash_signer import LocalSha256ManifestSigner
from dpp_cert.open_badge_builder import build_open_badge_credential
from dpp_cert.pdf_renderer import ReportLabCertificateRenderer

REPO_ROOT = Path(__file__).resolve().parents[1]
DAG_JSON = REPO_ROOT / "curriculum" / "dag.json"
OB_SCHEMA = REPO_ROOT / "curriculum" / "schemas" / "open_badge_v3.schema.json"
VERIFY_CLI = REPO_ROOT / "scripts" / "verify_certificate.py"


def _pass_all(module_ids: list[str]) -> dict[str, ModuleCompletion]:
    return {
        mid: ModuleCompletion(
            module_id=mid,
            mcq_score=0.92,
            rubric_score=0.88,
            tests_passed=True,
            artifact_sha256="a" * 64,
        )
        for mid in module_ids
    }


def test_gate_evaluator_all_four_tiers_and_dual_capstone() -> None:
    dag_data, _ = load_dag_json(DAG_JSON)

    # Incomplete foundations fails
    res_fail = evaluate_tier(dag_data, "foundations_micro", _pass_all(["M0", "M1"]))
    assert res_fail.eligible is False
    assert "M2" in res_fail.missing_modules

    # Foundations exact pass
    res_found = evaluate_tier(dag_data, "foundations_micro", _pass_all(["M0", "M1", "M2", "M3", "M4"]))
    assert res_found.eligible is True

    # SciML practitioner requires M12
    sciml_no_cap = _pass_all(["M0", "M2", "M4", "M6", "M7", "M8"])
    assert evaluate_tier(dag_data, "applied_practitioner_sciml", sciml_no_cap).eligible is False
    sciml_pass = _pass_all(["M0", "M2", "M4", "M6", "M7", "M8", "M12"])
    assert evaluate_tier(dag_data, "applied_practitioner_sciml", sciml_pass).eligible is True

    # Diagnostics practitioner requires M13
    diag_pass = _pass_all(["M0", "M1", "M3", "M5", "M9", "M10", "M11", "M13"])
    assert evaluate_tier(dag_data, "applied_practitioner_diagnostics", diag_pass).eligible is True

    # Research fellow requires extra_requirements + at least one capstone; both earns dual_capstone
    core_plus_one = _pass_all([f"M{i}" for i in range(13)])
    assert evaluate_tier(dag_data, "research_fellow", core_plus_one).eligible is False

    extras = {"blind_synthetic_recovery_audit", "negative_result_and_limitation_statement"}
    rf_single = evaluate_tier(dag_data, "research_fellow", core_plus_one, extra_requirements_met=extras)
    assert rf_single.eligible is True
    assert rf_single.earned_endorsements == ()

    core_plus_both = _pass_all([f"M{i}" for i in range(14)])
    rf_dual = evaluate_tier(dag_data, "research_fellow", core_plus_both, extra_requirements_met=extras)
    assert rf_dual.eligible is True
    assert rf_dual.earned_endorsements == ("dual_capstone",)


def test_open_badge_schema_sha256_tamper_and_pdf(tmp_path: Path) -> None:
    dag_data, dag_sha = load_dag_json(DAG_JSON)
    comps = _pass_all(["M0", "M1", "M2", "M3", "M4"])
    ev = evaluate_tier(dag_data, "foundations_micro", comps)
    learner = LearnerProfile(learner_id="alice-01", display_name="Alice Researcher")

    cred = build_open_badge_credential(
        learner, ev, comps, dag_sha256=dag_sha, curriculum_id=dag_data["curriculum_id"]
    )
    assert "proof" not in cred  # Phase 1 never fabricates DataIntegrityProof
    schema = json.loads(OB_SCHEMA.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(cred)

    artifact = LocalSha256ManifestSigner().sign(cred, dag_sha256=dag_sha)
    (tmp_path / "credential.json").write_text(json.dumps(artifact.credential, indent=2), encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps(artifact.manifest, indent=2), encoding="utf-8")
    pdf_path = ReportLabCertificateRenderer().render(artifact, tmp_path / "credential.pdf")
    assert pdf_path.exists() and pdf_path.stat().st_size > 1000

    reader = PdfReader(str(pdf_path))
    assert artifact.credential_id in str(reader.metadata.get("/Subject", ""))
    assert artifact.credential_sha256 in str(reader.metadata.get("/Subject", ""))

    # Offline CLI verify passes
    proc_ok = subprocess.run(
        [sys.executable, str(VERIFY_CLI), "--verify", str(tmp_path), "--dag", str(DAG_JSON), "--schema", str(OB_SCHEMA)],
        capture_output=True,
        text=True,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr

    # Tampering with 1 character breaks verification
    tampered = dict(artifact.credential)
    tampered["name"] = "Forged Title"
    (tmp_path / "credential.json").write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    proc_fail = subprocess.run(
        [sys.executable, str(VERIFY_CLI), "--verify", str(tmp_path), "--dag", str(DAG_JSON), "--schema", str(OB_SCHEMA)],
        capture_output=True,
        text=True,
    )
    assert proc_fail.returncode == 1
    assert "HASH_MISMATCH" in proc_fail.stderr


def test_verify_cli_dry_run_issue() -> None:
    for tier_id in (
        "foundations_micro",
        "applied_practitioner_sciml",
        "applied_practitioner_diagnostics",
        "research_fellow",
    ):
        proc = subprocess.run(
            [
                sys.executable,
                str(VERIFY_CLI),
                "--dry-run-issue",
                "--dag",
                str(DAG_JSON),
                "--schema",
                str(OB_SCHEMA),
                "--tier",
                tier_id,
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"{tier_id} failed:\n{proc.stderr}"
        assert f"PASS: dry-run issued & verified {tier_id}" in proc.stdout
