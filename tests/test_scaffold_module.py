"""Unit and CLI integration tests for scripts/scaffold_module.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "scaffold_module.py"
DAG_YAML = REPO_ROOT / "curriculum" / "dag.yaml"
MCQ_SCHEMA = REPO_ROOT / "curriculum" / "schemas" / "mcq.schema.json"
RUBRIC_SCHEMA = REPO_ROOT / "curriculum" / "schemas" / "rubric.schema.json"


def _load_scaffolder() -> Any:
    name = "scaffold_module_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def scaffolder() -> Any:
    return _load_scaffolder()


def test_dry_run_creates_nothing(
    scaffolder: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rc = scaffolder.main(
        ["--module-id", "M5", "--dag", str(DAG_YAML), "--modules-dir", str(tmp_path), "--dry-run"]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "DRY-RUN COMPLETE" in out
    assert list(tmp_path.iterdir()) == []


def test_scaffold_creates_schema_valid_assessments(
    scaffolder: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rc = scaffolder.main(
        ["--module-id", "M5", "--dag", str(DAG_YAML), "--modules-dir", str(tmp_path)]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "SCAFFOLD COMPLETE" in out

    mod_dir = tmp_path / "M05-stochastic-levy-lfsm"
    assert (mod_dir / "module.yaml").exists()
    assert (mod_dir / "tests" / "test_m05.py").exists()

    mcq_data = yaml.safe_load((mod_dir / "assessments" / "mcqs.yaml").read_text(encoding="utf-8"))
    mcq_schema = json.loads(MCQ_SCHEMA.read_text(encoding="utf-8"))
    Draft202012Validator(mcq_schema).validate(mcq_data)

    rubric_data = yaml.safe_load(
        (mod_dir / "assessments" / "rubrics" / "default_rubric.yaml").read_text(encoding="utf-8")
    )
    rubric_schema = json.loads(RUBRIC_SCHEMA.read_text(encoding="utf-8"))
    Draft202012Validator(rubric_schema).validate(rubric_data)


def test_conflict_refused_and_force_preserves_custom_files(
    scaffolder: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    args = ["--module-id", "M9", "--dag", str(DAG_YAML), "--modules-dir", str(tmp_path)]
    assert scaffolder.main(args) == 0
    capsys.readouterr()

    mod_dir = tmp_path / "M09-lrd-heavy-tails-variance-trap"
    custom = mod_dir / "notes" / "custom_derivation.md"
    custom.write_text("keep me", encoding="utf-8")

    rc_conflict = scaffolder.main(args)
    err = capsys.readouterr().err
    assert rc_conflict == 1
    assert "already exist" in err

    rc_force = scaffolder.main([*args, "--force"])
    assert rc_force == 0
    assert custom.read_text(encoding="utf-8") == "keep me"


def test_invalid_id_gives_canonical_hint_and_slug_drift_warns(
    scaffolder: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rc_bad = scaffolder.main(
        ["--module-id", "M09", "--dag", str(DAG_YAML), "--modules-dir", str(tmp_path), "--dry-run"]
    )
    err_bad = capsys.readouterr().err
    assert rc_bad == 1
    assert "Did you mean canonical ID 'M9'?" in err_bad

    (tmp_path / "M09-old-slug").mkdir()
    rc_ok = scaffolder.main(
        ["--module-id", "M9", "--dag", str(DAG_YAML), "--modules-dir", str(tmp_path), "--dry-run"]
    )
    err_warn = capsys.readouterr().err
    assert rc_ok == 0
    assert "WARN: Found existing directory 'M09-old-slug'" in err_warn
