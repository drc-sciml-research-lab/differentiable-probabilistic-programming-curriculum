"""Static, Marimo strict, headless execution, and Quarto registration tests for full_research."""

from __future__ import annotations

import py_compile
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_full_research_workbook_strict_and_headless() -> None:
    wb = REPO_ROOT / "workbooks" / "full_research_fellowship_lab.py"
    script = REPO_ROOT / "scripts" / "run_full_research_audit.py"
    for p in (wb, script):
        py_compile.compile(str(p), doraise=True)
    wb_text = wb.read_text(encoding="utf-8")
    for token in ("marimo.App", "mo.ui.run_button", "mo.stop", "plt.close(_fig)", "fellowship_sha256"):
        assert token in wb_text
    assert "def _(_" not in wb_text
    for line in wb_text.splitlines():
        for math_seg in line.split("$")[1::2]:
            assert "`" not in math_seg, f"Backtick inside $...$ math: {line!r}"
    assert script.read_text(encoding="utf-8").startswith("# /// script")

    chk = subprocess.run([sys.executable, "-m", "marimo", "check", "--strict", str(wb)], capture_output=True, text=True, check=False)
    assert chk.returncode == 0, f"marimo check failed:\n{chk.stdout}\n{chk.stderr}"
    run = subprocess.run([sys.executable, str(wb)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"app.run() failed:\n{run.stdout}\n{run.stderr}"


def test_quarto_registers_full_research_track() -> None:
    quarto = yaml.safe_load((REPO_ROOT / "docs" / "_quarto.yml").read_text(encoding="utf-8"))
    assert "full_research_track.md" in quarto["book"]["chapters"]
    doc_path = REPO_ROOT / "docs" / "full_research_track.md"
    assert doc_path.exists()
    txt = doc_path.read_text(encoding="utf-8")
    assert "dual_capstone" in txt and "negative_result_and_limitation_statement" in txt
