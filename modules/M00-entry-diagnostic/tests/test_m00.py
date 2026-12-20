"""Automated verification suite for M0: Entry Diagnostic & Calibration (pure Python + NumPy).

Verifies ``src/dpp_core/diagnostic.py`` by default.
Set ``DPP_GRADE_STARTER=1`` to grade ``labs/starter/lab_stub.py``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from dpp_cert.gate_evaluator import evaluate_tier, load_dag_json
from dpp_cert.interfaces import ModuleCompletion

MOD_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = MOD_DIR.parents[1]
STARTER_PATH = MOD_DIR / "labs" / "starter" / "lab_stub.py"
MCQS_PATH = MOD_DIR / "assessments" / "mcqs.yaml"
DAG_JSON = REPO_ROOT / "curriculum" / "dag.json"


def _load_target() -> Any:
    if os.environ.get("DPP_GRADE_STARTER") == "1":
        spec = importlib.util.spec_from_file_location("m00_starter_under_test", STARTER_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["m00_starter_under_test"] = mod
        spec.loader.exec_module(mod)
        return mod
    from dpp_core import diagnostic

    return diagnostic


TARGET = _load_target()


def _load_mcqs() -> dict[str, Any]:
    return yaml.safe_load(MCQS_PATH.read_text(encoding="utf-8"))


def _correct_key(item: dict[str, Any]) -> str:
    return next(k for k, v in item["options"].items() if v["correct"])


def _wrong_key(item: dict[str, Any]) -> str:
    return next(k for k, v in item["options"].items() if not v["correct"])


def test_array_broadcasting() -> None:
    """Pairwise distances validate 2D shapes; logsumexp softmax stays finite at +/-1000."""
    x = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 1.0]])
    y = np.array([[0.0, 0.0], [1.0, 1.0]])
    d2 = TARGET.pairwise_squared_distances(x, y)
    assert d2.shape == (3, 2)
    np.testing.assert_allclose(d2, [[0.0, 2.0], [25.0, 13.0], [2.0, 0.0]], atol=1e-13)

    with pytest.raises(ValueError):
        TARGET.pairwise_squared_distances(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        TARGET.pairwise_squared_distances(np.zeros((2, 3)), np.zeros((2, 4)))

    logits = np.array([[1000.0, 1001.0], [-1000.0, -999.0]])
    probs = TARGET.normalize_rows_logsumexp(logits)
    assert np.all(np.isfinite(probs))
    np.testing.assert_allclose(np.sum(probs, axis=1), [1.0, 1.0], atol=1e-14)
    expected_p0 = 1.0 / (1.0 + np.exp(1.0))
    np.testing.assert_allclose(probs[:, 0], [expected_p0, expected_p0], rtol=1e-13)


def test_eigendecomposition_sanity() -> None:
    """Symmetric eigh recovers SPD spectrum accurately, detects indefinite, rejects asymmetric."""
    a_spd = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 2.0]])
    res = TARGET.symmetric_spectral_check(a_spd)
    assert res["is_spd"] is True
    assert res["orthogonality_error"] < 1e-13
    assert res["reconstruction_rel_error"] < 1e-13
    np.testing.assert_allclose(res["condition_number"], np.linalg.cond(a_spd), rtol=1e-12)

    a_indef = np.array([[1.0, 2.0], [2.0, 1.0]])
    assert TARGET.symmetric_spectral_check(a_indef)["is_spd"] is False

    with pytest.raises(ValueError):
        TARGET.symmetric_spectral_check(np.array([[1.0, 2.0], [0.0, 1.0]]))


def test_diagnostic_scoring_and_routing_branches() -> None:
    """Verify bypass eligibility, M1-only, M2-only, and failing-score routing logic."""
    mcqs = _load_mcqs()
    items = mcqs["items"]
    checks_ok = {"array_broadcasting": True, "eigendecomposition_sanity": True}

    # All correct -> reading bypass eligible
    all_right = {it["id"]: _correct_key(it) for it in items}
    rep_hi = TARGET.build_diagnostic_report(
        "u1",
        TARGET.score_diagnostic_mcqs(mcqs, all_right),
        checks_ok,
        generated_at="2026-12-20T00:00:00Z",
    )
    assert rep_hi["gate_passed"] is True
    assert rep_hi["routing"]["reading_bypass_eligible"] is True
    assert rep_hi["routing"]["recommended_entry"] == "M1+M2 (reading-bypass eligible)"

    # Weak analysis (1/3) -> routes to M1 (overall 10/12 = 0.833 passes gate)
    weak_m1 = dict(all_right)
    weak_m1["M0-MCQ-001"] = _wrong_key(items[0])
    weak_m1["M0-MCQ-002"] = _wrong_key(items[1])
    rep_m1 = TARGET.build_diagnostic_report("u2", TARGET.score_diagnostic_mcqs(mcqs, weak_m1), checks_ok)
    assert rep_m1["gate_passed"] is True
    assert rep_m1["routing"]["recommended_entry"] == "M1"
    assert len(rep_m1["triggered_misconceptions"]) == 2

    # Weak python_numpy (1/3) -> routes to M2 (overall 10/12 = 0.833 passes gate)
    weak_m2 = dict(all_right)
    weak_m2["M0-MCQ-010"] = _wrong_key(items[9])
    weak_m2["M0-MCQ-011"] = _wrong_key(items[10])
    rep_m2 = TARGET.build_diagnostic_report("u3", TARGET.score_diagnostic_mcqs(mcqs, weak_m2), checks_ok)
    assert rep_m2["gate_passed"] is True
    assert rep_m2["routing"]["recommended_entry"] == "M2"

    # Score < 0.75 -> gate_passed is False
    too_few = {it["id"]: (_correct_key(it) if i < 6 else _wrong_key(it)) for i, it in enumerate(items)}
    rep_fail = TARGET.build_diagnostic_report("u4", TARGET.score_diagnostic_mcqs(mcqs, too_few), checks_ok)
    assert rep_fail["gate_passed"] is False


def test_diagnostic_report_artifact_and_cert_compatibility(tmp_path: Path) -> None:
    """Report SHA-256 is deterministic and compatible with dpp_cert gate evaluation."""
    from dpp_core.diagnostic import write_diagnostic_report

    mcqs = _load_mcqs()
    all_right = {it["id"]: _correct_key(it) for it in mcqs["items"]}
    summary = TARGET.score_diagnostic_mcqs(mcqs, all_right)
    checks_ok = {"array_broadcasting": True, "eigendecomposition_sanity": True}

    r1 = TARGET.build_diagnostic_report(
        "alice", summary, checks_ok, generated_at="2026-12-20T00:00:00Z"
    )
    r2 = TARGET.build_diagnostic_report(
        "alice", summary, checks_ok, generated_at="2026-12-20T00:00:00Z"
    )
    assert r1["report_sha256"] == r2["report_sha256"]

    out_path = write_diagnostic_report(r1, tmp_path / "diagnostic_report.json")
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["module_id"] == "M0"
    assert loaded["report_sha256"] == r1["report_sha256"]

    # Confirm dpp_cert accepts M0 completion record with report_sha256
    dag_data, _ = load_dag_json(DAG_JSON)
    comps = {
        mid: ModuleCompletion(
            module_id=mid,
            mcq_score=1.0 if mid == "M0" else 0.90,
            rubric_score=None if mid == "M0" else 0.85,
            tests_passed=True,
            artifact_sha256=r1["report_sha256"] if mid == "M0" else "b" * 64,
        )
        for mid in ("M0", "M1", "M2", "M3", "M4")
    }
    ev = evaluate_tier(dag_data, "foundations_micro", comps)
    assert ev.eligible is True
