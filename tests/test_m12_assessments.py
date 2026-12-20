"""Schema, LaTeX, Marimo strict, and headless execution tests for M12 Capstone A."""

from __future__ import annotations

import json
import py_compile
import subprocess
import sys
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[1]
M12_DIR = REPO_ROOT / "modules" / "M12-capstone-neural-dynamics-engine"
MCQ_SCHEMA = REPO_ROOT / "curriculum" / "schemas" / "mcq.schema.json"
RUBRIC_SCHEMA = REPO_ROOT / "curriculum" / "schemas" / "rubric.schema.json"


def test_m12_mcqs_schema_latex_and_misconceptions() -> None:
    data = yaml.safe_load((M12_DIR / "assessments" / "mcqs.yaml").read_text(encoding="utf-8"))
    Draft202012Validator(json.loads(MCQ_SCHEMA.read_text(encoding="utf-8"))).validate(data)
    assert data["module_id"] == "M12" and data["min_pass_score"] == 0.85 and len(data["items"]) == 8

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
                assert isinstance(mid, str) and mid.startswith("M12-MISC-") and mid not in seen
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


def test_m12_rubric_short_answer_template_and_module_yaml() -> None:
    rubric = yaml.safe_load((M12_DIR / "assessments" / "rubrics" / "default_rubric.yaml").read_text(encoding="utf-8"))
    Draft202012Validator(json.loads(RUBRIC_SCHEMA.read_text(encoding="utf-8"))).validate(rubric)
    assert rubric["min_weighted_score"] == 0.85
    assert rubric["required_reviews"] == ["self_audit", "independent_or_panel_rubric_review"]
    assert abs(sum(c["weight"] for c in rubric["criteria"]) - 1.0) < 1e-9
    assert (M12_DIR / rubric["calibrated_exemplars_ref"]).exists()
    template_txt = (M12_DIR / "mini_project" / "report_template.md").read_text(encoding="utf-8")
    for sec in rubric["required_sections"]:
        assert sec in template_txt
    assert "TODO" not in template_txt
    sa = yaml.safe_load((M12_DIR / "assessments" / "short_answer.yaml").read_text(encoding="utf-8"))
    assert sa["module_id"] == "M12" and len(sa["items"]) == 4
    mod = yaml.safe_load((M12_DIR / "module.yaml").read_text(encoding="utf-8"))
    assert mod["id"] == "M12" and mod["status"] == "active"


def test_m12_python_files_marimo_strict_and_headless_run() -> None:
    wb = M12_DIR / "workbooks" / "neural_dynamics_engine_capstone_lab.py"
    sim = M12_DIR / "simulations" / "build_engine_paper_artifacts.py"
    stub = M12_DIR / "labs" / "starter" / "lab_stub.py"
    for p in (wb, sim, stub):
        py_compile.compile(str(p), doraise=True)
    wb_text = wb.read_text(encoding="utf-8")
    for token in ("marimo.App", "mo.ui.run_button", "mo.stop", "plt.close(_fig)", "figures_sha256"):
        assert token in wb_text
    assert "def _(_" not in wb_text
    for line in wb_text.splitlines():
        for math_seg in line.split("$")[1::2]:
            assert "`" not in math_seg, f"Backtick inside $...$ math: {line!r}"
    assert sim.read_text(encoding="utf-8").startswith("# /// script")

    chk = subprocess.run([sys.executable, "-m", "marimo", "check", "--strict", str(wb)], capture_output=True, text=True, check=False)
    assert chk.returncode == 0, f"marimo check failed:\n{chk.stdout}\n{chk.stderr}"
    run = subprocess.run([sys.executable, str(wb)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"app.run() failed:\n{run.stdout}\n{run.stderr}"
