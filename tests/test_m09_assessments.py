"""Schema and structural validation tests for M09 golden exemplar artifacts."""

from __future__ import annotations

import json
import py_compile
import subprocess
import sys
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[1]
M09_DIR = REPO_ROOT / "modules" / "M09-lrd-heavy-tails-variance-trap"
MCQ_SCHEMA = REPO_ROOT / "curriculum" / "schemas" / "mcq.schema.json"
RUBRIC_SCHEMA = REPO_ROOT / "curriculum" / "schemas" / "rubric.schema.json"


def test_m09_mcqs_schema_and_misconceptions() -> None:
    path = M09_DIR / "assessments" / "mcqs.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    schema = json.loads(MCQ_SCHEMA.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(data)

    assert data["module_id"] == "M9"
    assert len(data["items"]) >= 8
    seen_misc: set[str] = set()
    for item in data["items"]:
        correct_opts = [k for k, v in item["options"].items() if v["correct"]]
        assert len(correct_opts) == 1, f"{item['id']} must have exactly 1 correct option"
        for opt_key, opt in item["options"].items():
            if opt["correct"]:
                assert opt["misconception_id"] is None
            else:
                mid = opt["misconception_id"]
                assert isinstance(mid, str) and mid.startswith("M9-MISC-")
                assert mid not in seen_misc, f"Duplicate misconception_id {mid} at {item['id']}.{opt_key}"
                seen_misc.add(mid)


def test_m09_rubric_schema_and_weights_sum_to_one() -> None:
    path = M09_DIR / "assessments" / "rubrics" / "default_rubric.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    schema = json.loads(RUBRIC_SCHEMA.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(data)

    total_weight = sum(c["weight"] for c in data["criteria"])
    assert abs(total_weight - 1.0) < 1e-9, f"Rubric weights sum to {total_weight}"
    assert "calibrated_exemplars_ref" in data
    assert (M09_DIR / data["calibrated_exemplars_ref"]).exists()


def test_m09_short_answer_and_module_yaml() -> None:
    sa = yaml.safe_load((M09_DIR / "assessments" / "short_answer.yaml").read_text(encoding="utf-8"))
    assert sa["module_id"] == "M9"
    assert len(sa["items"]) >= 4
    assert any(it.get("required_proof_check") == "mfdfa_crossover_and_d_vs_H_separation" for it in sa["items"])
    assert all(it["solution_location"] == "private-companion-repo" for it in sa["items"])

    mod = yaml.safe_load((M09_DIR / "module.yaml").read_text(encoding="utf-8"))
    assert mod["id"] == "M9"
    assert mod["status"] == "golden_exemplar"
    assert len(mod["learning_objectives"]) >= 5


def test_m09_python_files_compile_and_marimo_contract() -> None:
    wb = M09_DIR / "workbooks" / "variance_trap_lab.py"
    sim = M09_DIR / "simulations" / "crossover_sweep.py"
    stub = M09_DIR / "labs" / "starter" / "lab_stub.py"
    for p in (wb, sim, stub):
        assert p.exists(), f"Missing {p}"
        py_compile.compile(str(p), doraise=True)

    wb_text = wb.read_text(encoding="utf-8")
    assert "marimo.App" in wb_text or "mo.App" in wb_text
    assert "mo.ui.run_button" in wb_text
    assert "mo.stop" in wb_text
    assert "jax.block_until_ready" in wb_text

    check_res = subprocess.run(
        [sys.executable, "-m", "marimo", "check", "--strict", str(wb)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert check_res.returncode == 0, f"marimo check --strict failed:\n{check_res.stdout}\n{check_res.stderr}"

    sim_text = sim.read_text(encoding="utf-8")
    assert sim_text.startswith("# /// script")
