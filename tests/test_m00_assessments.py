"""Schema, structural, and zero-JAX-dependency tests for M00 Entry Diagnostic."""

from __future__ import annotations

import ast
import json
import py_compile
import subprocess
import sys
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[1]
M00_DIR = REPO_ROOT / "modules" / "M00-entry-diagnostic"
DIAG_MODULE = REPO_ROOT / "src" / "dpp_core" / "diagnostic.py"
MCQ_SCHEMA = REPO_ROOT / "curriculum" / "schemas" / "mcq.schema.json"
RUBRIC_SCHEMA = REPO_ROOT / "curriculum" / "schemas" / "rubric.schema.json"


def _imports_jax(py_path: Path) -> bool:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "jax" or alias.name.startswith("jax."):
                    return True
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "jax" or node.module.startswith("jax."):
                return True
    return False


def test_m00_mcqs_schema_strands_and_misconceptions() -> None:
    data = yaml.safe_load((M00_DIR / "assessments" / "mcqs.yaml").read_text(encoding="utf-8"))
    schema = json.loads(MCQ_SCHEMA.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(data)

    assert data["module_id"] == "M0"
    assert data["min_pass_score"] == 0.75
    assert len(data["items"]) == 12

    seen_misc: set[str] = set()
    obj_counts: dict[str, int] = {}
    for item in data["items"]:
        obj = item["objective_ref"]
        obj_counts[obj] = obj_counts.get(obj, 0) + 1
        correct_opts = [k for k, v in item["options"].items() if v["correct"]]
        assert len(correct_opts) == 1, f"{item['id']} must have exactly 1 correct option"
        for opt_key, opt in item["options"].items():
            if opt["correct"]:
                assert opt["misconception_id"] is None
            else:
                mid = opt["misconception_id"]
                assert isinstance(mid, str) and mid.startswith("M0-MISC-")
                assert mid not in seen_misc, f"Duplicate misconception_id {mid} at {item['id']}.{opt_key}"
                seen_misc.add(mid)

    assert obj_counts == {"M0-LO1": 3, "M0-LO2": 3, "M0-LO3": 3, "M0-LO4": 3}
    assert len(seen_misc) == 36

    # Ensure LaTeX math strings are balanced, uncorrupted by YAML escapes, and free of raw ASCII leftovers.
    import re

    bad_escapes = ("\x08", "\x0c", "\t", "\r")
    raw_ascii_patterns = (r"(?<!\\)int_1\^infty", r"(?<!\\)int_0\^1", r"df/dtheta")
    for item in data["items"]:
        texts = [item["stem"]]
        for opt in item["options"].values():
            texts.append(opt["text"])
            texts.append(opt["feedback"])
        for txt in texts:
            assert not any(ch in txt for ch in bad_escapes), f"Control char escape in {item['id']}: {txt!r}"
            assert txt.count("$") % 2 == 0, f"Unbalanced $ delimiter in {item['id']}: {txt!r}"
            for pat in raw_ascii_patterns:
                assert re.search(pat, txt) is None, f"Raw ASCII math {pat!r} remaining in {item['id']}: {txt!r}"

    import marimo as mo

    for item in data["items"]:
        opt_lines = "\n".join(f"- **{k}.** {v['text']}" for k, v in item["options"].items())
        card_html = mo.md(
            "\n\n".join(
                [
                    "---",
                    f"**{item['id']}** *(Strand: Test · `{item['objective_ref']}`)*",
                    item["stem"],
                    opt_lines,
                ]
            )
        ).text
        assert "<pre>" not in card_html, f"Unexpected <pre> code block in rendered card for {item['id']}"
        combined_md = item["stem"] + "\n" + opt_lines
        if "$" in combined_md:
            assert "<marimo-tex" in card_html, f"Missing <marimo-tex> in rendered card for {item['id']}"

    sample_misc = []
    for item in data["items"][:2]:
        wrong_opt = next(v for v in item["options"].values() if not v["correct"])
        sample_misc.append(
            f"- **`{wrong_opt['misconception_id']}`** (`{item['id']}`, strand `analysis`): {wrong_opt['feedback']}"
        )
    misc_lines = "\n".join(sample_misc)
    summary_html = mo.md(
        "\n\n".join(
            [
                (
                    "**Overall MCQ Score:** `10/12` (`83.3%`) · **Recommended Entry:** `M1` · "
                    "**Reading-Bypass Eligible:** `False`  \n"
                    "Saved locally as `diagnostic_report.json` (`report_sha256=0123456789abcdef...`)."
                ),
                "#### Triggered Misconceptions & Targeted Remediation",
                misc_lines,
            ]
        )
    ).text
    assert "<pre>" not in summary_html, "Unexpected <pre> code block in rendered misconception summary"
    if "$" in misc_lines:
        assert "<marimo-tex" in summary_html, "Missing <marimo-tex> in rendered misconception summary"


def test_m00_rubric_short_answer_and_module_yaml() -> None:
    rubric = yaml.safe_load(
        (M00_DIR / "assessments" / "rubrics" / "default_rubric.yaml").read_text(encoding="utf-8")
    )
    schema = json.loads(RUBRIC_SCHEMA.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(rubric)
    assert abs(sum(c["weight"] for c in rubric["criteria"]) - 1.0) < 1e-9

    sa = yaml.safe_load((M00_DIR / "assessments" / "short_answer.yaml").read_text(encoding="utf-8"))
    assert sa["module_id"] == "M0"
    assert len(sa["items"]) == 4
    assert all(it["solution_location"] == "private-companion-repo" for it in sa["items"])

    mod = yaml.safe_load((M00_DIR / "module.yaml").read_text(encoding="utf-8"))
    assert mod["id"] == "M0"
    assert mod["status"] == "active"
    assert mod["deliverable"]["stack"] == ["python", "numpy"]
    assert mod["mastery_gate"]["gate_artifacts"] == ["diagnostic_report.json"]


def test_m00_python_files_compile_zero_jax_and_marimo_contract() -> None:
    wb = M00_DIR / "workbooks" / "entry_diagnostic_lab.py"
    sim = M00_DIR / "simulations" / "calibration_traps.py"
    stub = M00_DIR / "labs" / "starter" / "lab_stub.py"
    tests = M00_DIR / "tests" / "test_m00.py"

    for p in (DIAG_MODULE, wb, sim, stub, tests):
        assert p.exists(), f"Missing {p}"
        py_compile.compile(str(p), doraise=True)
        assert not _imports_jax(p), f"M0 artifact must remain pure Python + NumPy (found jax import in {p})"

    wb_text = wb.read_text(encoding="utf-8")
    assert "marimo.App" in wb_text
    assert "mo.ui.run_button" in wb_text
    assert "mo.stop" in wb_text
    assert "plt.close(_fig)" in wb_text
    assert "save_toggle" not in wb_text
    assert "gitignored" not in wb_text
    assert "inline=True" in wb_text
    assert "mo.download" in wb_text
    assert "mo.ui.dictionary" in wb_text

    check_res = subprocess.run(
        [sys.executable, "-m", "marimo", "check", "--strict", str(wb)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert check_res.returncode == 0, f"marimo check --strict failed:\n{check_res.stdout}\n{check_res.stderr}"

    run_res = subprocess.run(
        [sys.executable, str(wb)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_res.returncode == 0, f"headless app.run() failed:\n{run_res.stdout}\n{run_res.stderr}"

    sim_text = sim.read_text(encoding="utf-8")
    assert sim_text.startswith("# /// script")
