"""Schema, LaTeX, Marimo strict, and headless execution tests for M1."""

from __future__ import annotations

import json
import py_compile
import re
import subprocess
import sys
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[1]
M01_DIR = REPO_ROOT / "modules" / "M01-measure-lp-foundations"
MCQ_SCHEMA = REPO_ROOT / "curriculum" / "schemas" / "mcq.schema.json"
RUBRIC_SCHEMA = REPO_ROOT / "curriculum" / "schemas" / "rubric.schema.json"


def test_m01_mcqs_schema_latex_and_misconceptions() -> None:
    data = yaml.safe_load((M01_DIR / "assessments" / "mcqs.yaml").read_text(encoding="utf-8"))
    Draft202012Validator(json.loads(MCQ_SCHEMA.read_text(encoding="utf-8"))).validate(data)
    assert data["module_id"] == "M1"
    assert data["min_pass_score"] == 0.85
    assert len(data["items"]) == 10

    seen: set[str] = set()
    bad_escapes = ("\x08", "\x0c", "\t", "\r")
    import marimo as mo

    for item in data["items"]:
        correct = [k for k, v in item["options"].items() if v["correct"]]
        assert len(correct) == 1
        for opt in item["options"].values():
            if opt["correct"]:
                assert opt["misconception_id"] is None
            else:
                mid = opt["misconception_id"]
                assert isinstance(mid, str) and mid.startswith("M1-MISC-")
                assert mid not in seen
                seen.add(mid)
            for txt in (item["stem"], opt["text"], opt["feedback"]):
                assert not any(c in txt for c in bad_escapes), f"Bad escape in {item['id']}: {txt!r}"
                assert txt.count("$") % 2 == 0, f"Unbalanced $ in {item['id']}: {txt!r}"
                assert re.search(r"(?<!\\)int_0\^infty", txt) is None
        opt_lines = "\n".join(f"- **{k}.** {v['text']}" for k, v in item["options"].items())
        html = mo.md("\n\n".join(["---", f"**{item['id']}**", item["stem"], opt_lines])).text
        assert "<pre>" not in html
        if "$" in item["stem"] + opt_lines:
            assert "<marimo-tex" in html
    assert len(seen) == 30


def test_m01_rubric_short_answer_and_module_yaml() -> None:
    rubric = yaml.safe_load((M01_DIR / "assessments" / "rubrics" / "default_rubric.yaml").read_text(encoding="utf-8"))
    Draft202012Validator(json.loads(RUBRIC_SCHEMA.read_text(encoding="utf-8"))).validate(rubric)
    assert abs(sum(c["weight"] for c in rubric["criteria"]) - 1.0) < 1e-9
    assert (M01_DIR / rubric["calibrated_exemplars_ref"]).exists()

    sa = yaml.safe_load((M01_DIR / "assessments" / "short_answer.yaml").read_text(encoding="utf-8"))
    assert sa["module_id"] == "M1" and len(sa["items"]) == 4
    assert any(it.get("required_proof_check") == "moment_divergence_for_p_ge_alpha" for it in sa["items"])
    assert all(it["solution_location"] == "private-companion-repo" for it in sa["items"])

    mod = yaml.safe_load((M01_DIR / "module.yaml").read_text(encoding="utf-8"))
    assert mod["id"] == "M1" and mod["status"] == "active"


def test_m01_python_files_marimo_strict_and_headless_run() -> None:
    wb = M01_DIR / "workbooks" / "measure_lp_lab.py"
    sim = M01_DIR / "simulations" / "cf_inversion_sweep.py"
    stub = M01_DIR / "labs" / "starter" / "lab_stub.py"
    for p in (wb, sim, stub):
        py_compile.compile(str(p), doraise=True)
    wb_text = wb.read_text(encoding="utf-8")
    for token in ("marimo.App", "mo.ui.run_button", "mo.stop", "jax.block_until_ready", "plt.close(_fig)"):
        assert token in wb_text
    for line in wb_text.splitlines():
        parts = line.split("$")
        for math_seg in parts[1::2]:
            assert "`" not in math_seg, f"Backtick inside $...$ math: {line!r}"
    assert sim.read_text(encoding="utf-8").startswith("# /// script")

    chk = subprocess.run([sys.executable, "-m", "marimo", "check", "--strict", str(wb)], capture_output=True, text=True, check=False)
    assert chk.returncode == 0, f"marimo check failed:\n{chk.stdout}\n{chk.stderr}"
    run = subprocess.run([sys.executable, str(wb)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"app.run() failed:\n{run.stdout}\n{run.stderr}"
