"""Schema, LaTeX, Marimo strict, and headless execution tests for M13 Capstone."""

from __future__ import annotations

import json
import py_compile
import subprocess
import sys
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[1]
M13_DIR = REPO_ROOT / "modules" / "M13-capstone-dependency-atlas"
MCQ_SCHEMA = REPO_ROOT / "curriculum" / "schemas" / "mcq.schema.json"
RUBRIC_SCHEMA = REPO_ROOT / "curriculum" / "schemas" / "rubric.schema.json"


def test_m13_mcqs_schema_latex_and_misconceptions() -> None:
    data = yaml.safe_load((M13_DIR / "assessments" / "mcqs.yaml").read_text(encoding="utf-8"))
    Draft202012Validator(json.loads(MCQ_SCHEMA.read_text(encoding="utf-8"))).validate(data)
    assert data["module_id"] == "M13" and data["min_pass_score"] == 0.85 and len(data["items"]) == 8

    seen: set[str] = set()
    bad_escapes = ("\x08", "\x0c", "\t", "\r")
    import marimo as mo

    for item in data["items"]:
        assert sum(1 for v in item["options"].values() if v["correct"]) == 1
        for opt in item["options"].values():
            if opt["correct"]:
                assert opt["misconception_id"] is None
            else:
                mid = opt["misconception_id"]
                assert isinstance(mid, str) and mid.startswith("M13-MISC-") and mid not in seen
                seen.add(mid)
            for txt in (item["stem"], opt["text"], opt["feedback"]):
                assert not any(c in txt for c in bad_escapes)
                assert txt.count("$") % 2 == 0
        opt_lines = "\n".join(f"- **{k}.** {v['text']}" for k, v in item["options"].items())
        html = mo.md("\n\n".join(["---", f"**{item['id']}**", item["stem"], opt_lines])).text
        assert "<pre>" not in html
        if "$" in item["stem"] + opt_lines:
            assert "<marimo-tex" in html
    assert len(seen) == 24


def test_m13_capstone_rubric_short_answer_and_module_yaml() -> None:
    rubric = yaml.safe_load((M13_DIR / "assessments" / "rubrics" / "default_rubric.yaml").read_text(encoding="utf-8"))
    Draft202012Validator(json.loads(RUBRIC_SCHEMA.read_text(encoding="utf-8"))).validate(rubric)
    assert abs(sum(c["weight"] for c in rubric["criteria"]) - 1.0) < 1e-9
    assert rubric["min_weighted_score"] == 0.85
    assert rubric["required_reviews"] == ["self_audit", "independent_or_panel_rubric_review"]
    assert rubric["required_sections"] == [
        "moment_and_regularity_regime_map",
        "identifiability_and_mimicry_audit",
        "limitations_and_negative_results",
    ]
    assert (M13_DIR / rubric["calibrated_exemplars_ref"]).exists()
    template = (M13_DIR / "mini_project" / "report_template.md").read_text(encoding="utf-8")
    for sec in rubric["required_sections"]:
        assert sec in template

    sa = yaml.safe_load((M13_DIR / "assessments" / "short_answer.yaml").read_text(encoding="utf-8"))
    assert sa["module_id"] == "M13" and len(sa["items"]) == 4
    mod = yaml.safe_load((M13_DIR / "module.yaml").read_text(encoding="utf-8"))
    assert mod["id"] == "M13" and mod["status"] == "active"


def test_m13_python_files_marimo_strict_and_headless_run() -> None:
    wb = M13_DIR / "workbooks" / "dependency_atlas_monograph_lab.py"
    sim = M13_DIR / "simulations" / "build_atlas_monograph.py"
    stub = M13_DIR / "labs" / "starter" / "lab_stub.py"
    for p in (wb, sim, stub):
        py_compile.compile(str(p), doraise=True)
    wb_text = wb.read_text(encoding="utf-8")
    for token in ("marimo.App", "mo.ui.run_button", "mo.stop", "jax.block_until_ready", "plt.close(_fig)"):
        assert token in wb_text
    for line in wb_text.splitlines():
        for math_seg in line.split("$")[1::2]:
            assert "`" not in math_seg, f"Backtick inside $...$ math: {line!r}"
    assert sim.read_text(encoding="utf-8").startswith("# /// script")

    chk = subprocess.run([sys.executable, "-m", "marimo", "check", "--strict", str(wb)], capture_output=True, text=True, check=False)
    assert chk.returncode == 0, f"marimo check failed:\n{chk.stdout}\n{chk.stderr}"
    run = subprocess.run([sys.executable, str(wb)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"app.run() failed:\n{run.stdout}\n{run.stderr}"
    assert "def _(_" not in wb_text and "    _dag_json," not in wb_text
