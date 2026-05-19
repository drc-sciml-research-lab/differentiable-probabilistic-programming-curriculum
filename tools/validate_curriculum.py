from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import json
import jsonschema
import yaml


def load_yaml(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def assert_unique(values: list[str], label: str) -> None:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    if duplicates:
        raise ValueError(f"Duplicate {label}: {sorted(duplicates)}")


def validate_cross_references(root: Path, data: dict[str, Any]) -> None:
    part_ids = {part["id"] for part in data["parts"]}
    module_ids = {module["id"] for module in data["modules"]}

    for module in data["modules"]:
        if module["part_id"] not in part_ids:
            raise ValueError(f"{module['id']} references unknown part {module['part_id']}")

        for prereq in module["prerequisites"]:
            if prereq not in module_ids:
                raise ValueError(f"{module['id']} references unknown prerequisite {prereq}")

        for lab in module["labs"]:
            path = root / lab["path"]
            if not path.exists():
                raise FileNotFoundError(f"Missing lab path for {module['id']}: {lab['path']}")

        for notebook in module["notebooks"]:
            path = root / notebook
            if not path.exists():
                raise FileNotFoundError(f"Missing notebook for {module['id']}: {notebook}")

    for track in data.get("capstone_tracks", []):
        for module_id in track["recommended_modules"]:
            if module_id not in module_ids:
                raise ValueError(f"Capstone track {track['id']} references unknown module {module_id}")

    for rubric in data.get("rubrics", []):
        path = root / rubric["path"]
        if not path.exists():
            raise FileNotFoundError(f"Missing rubric path: {rubric['path']}")


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: python tools/validate_curriculum.py curriculum/index.yml schema/curriculum.schema.json")
        return 2

    curriculum_path = Path(sys.argv[1])
    schema_path = Path(sys.argv[2])
    root = Path.cwd()

    data = load_yaml(curriculum_path)
    schema = load_json(schema_path)

    jsonschema.validate(instance=data, schema=schema)

    assert_unique([p["id"] for p in data["parts"]], "part IDs")
    assert_unique([m["id"] for m in data["modules"]], "module IDs")
    assert_unique([m["slug"] for m in data["modules"]], "module slugs")
    validate_cross_references(root, data)

    print(f"Validated {len(data['modules'])} modules across {len(data['parts'])} parts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
