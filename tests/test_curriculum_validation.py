from __future__ import annotations

from pathlib import Path

from tools.validate_curriculum import main


def test_curriculum_validation_script(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    monkeypatch.setattr(
        "sys.argv",
        ["validate_curriculum.py", "curriculum/index.yml", "schema/curriculum.schema.json"],
    )
    assert main() == 0
