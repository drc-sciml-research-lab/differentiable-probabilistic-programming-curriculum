"""Schema, LaTeX, Marimo strict, and headless execution tests for M5."""

from __future__ import annotations

import json
import py_compile
import subprocess
import sys
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[1]
M05_DIR = REPO_ROOT / "modules" / "M05-stochastic-levy-lfsm"
MCQ_SCHEMA = REPO_ROOT / "curriculum" / "schemas" / "mcq.schema.json"
RUBRIC_SCHEMA = REPO_ROOT / "curriculum" / "schemas" / "rubric.schema.json"


def test_m05_mcqs_schema_latex_and_misconceptions() -> None:
    data = yaml.safe_load((M05_DIR / "assessments" / "mcqs.yaml").read_text(encoding="utf-8"))
    Draft202012Validator(json.loads(MCQ_SCHEMA.read_text(encoding="utf-8"))).validate(data)
    assert data["module_id"] == "M5" and data["min_pass_score"] == 0.85 and len(data["items"]) == 10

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
                assert isinstance(mid, str) and mid.startswith("M5-MISC-") and mid not in seen
                seen.add(mid)
            for txt in (item["stem"], opt["text"], opt["feedback"]):
                assert not any(c in txt for c in bad_escapes)
                assert txt.count("$") % 2 == 0
        opt_lines = "\n".join(f"- **{k}.** {v['text']}" for k, v in item["options"].items())
        html = mo.md("\n\n".join(["---", f"**{item['id']}**", item["stem"], opt_lines])).text
        assert "<pre>" not in html
        if "$" in item["stem"] + opt_lines:
            assert "<marimo-tex" in html
    assert len(seen) == 30


def test_m05_rubric_short_answer_and_module_yaml() -> None:
    rubric = yaml.safe_load((M05_DIR / "assessments" / "rubrics" / "default_rubric.yaml").read_text(encoding="utf-8"))
    Draft202012Validator(json.loads(RUBRIC_SCHEMA.read_text(encoding="utf-8"))).validate(rubric)
    assert abs(sum(c["weight"] for c in rubric["criteria"]) - 1.0) < 1e-9
    assert (M05_DIR / rubric["calibrated_exemplars_ref"]).exists()
    sa = yaml.safe_load((M05_DIR / "assessments" / "short_answer.yaml").read_text(encoding="utf-8"))
    assert sa["module_id"] == "M5" and len(sa["items"]) == 4
    assert any(it.get("required_proof_check") == "lfsm_gagliardo_finiteness_iff_s_lt_H_and_p_lt_alpha" for it in sa["items"])
    mod = yaml.safe_load((M05_DIR / "module.yaml").read_text(encoding="utf-8"))
    assert mod["id"] == "M5" and mod["status"] == "active"


def test_m05_python_files_marimo_strict_and_headless_run() -> None:
    wb = M05_DIR / "workbooks" / "stochastic_levy_lfsm_lab.py"
    sim = M05_DIR / "simulations" / "levy_lfsm_benchmark.py"
    stub = M05_DIR / "labs" / "starter" / "lab_stub.py"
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
