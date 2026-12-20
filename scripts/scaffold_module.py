#!/usr/bin/env python3
"""Generate a standardized module directory skeleton from curriculum/dag.yaml.

Matches the CLI contract expected by Makefile and validate-curriculum.yml:
  python scripts/scaffold_module.py \
    --module-id M9 \
    --dag curriculum/dag.yaml \
    --modules-dir modules \
    [--dry-run] [--force]

Safety & determinism guarantees:
  - Rejects duplicate YAML keys (StrictSafeLoader) and malformed DAG entries.
  - Never uses rmtree: --force overwrites only managed skeleton files, leaving
    custom notes, notebooks, and scripts untouched.
  - Omits timestamps so repeated dry-runs and diffs stay deterministic.
  - Keeps generated stubs JAX-import-free so py_compile and pytest collection
    succeed before lab dependencies are installed.
"""

from __future__ import annotations

import argparse
import json
import keyword
import re
import sys
from pathlib import Path
from typing import Any

import yaml

MODULE_ID_RE = re.compile(r"^M(?:0|[1-9]\d*)$")
LOOSE_MODULE_ID_RE = re.compile(r"^[mM]0*(\d+)$")
SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


class StrictSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate mapping keys."""


def _construct_unique_mapping(
    loader: StrictSafeLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, (str, int, float, bool, type(None))):
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"unhashable mapping key {key!r}",
                key_node.start_mark,
            )
        if key in mapping:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


StrictSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def _dump_yaml(payload: dict[str, Any], header_comments: list[str] | None = None) -> str:
    body = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, width=100)
    if not header_comments:
        return body if body.endswith("\n") else body + "\n"
    header = "\n".join(f"# {line}" if line else "#" for line in header_comments)
    return f"{header}\n{body}"


def _first_not_none(*values: Any, default: Any) -> Any:
    for val in values:
        if val is not None:
            return val
    return default


def _to_test_func_name(raw: str, seen: set[str]) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_]+", "_", raw).strip("_").lower()
    if not cleaned:
        cleaned = "check"
    if cleaned[0].isdigit() or keyword.iskeyword(cleaned):
        cleaned = f"check_{cleaned}"
    base = cleaned if cleaned.startswith("test_") else f"test_{cleaned}"
    candidate = base
    counter = 2
    while candidate in seen:
        candidate = f"{base}_{counter}"
        counter += 1
    seen.add(candidate)
    return candidate


def load_manifest(path: Path) -> dict[str, Any]:
    """Load a canonical DAG YAML or compiled JSON manifest."""
    raw_text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(raw_text)
    else:
        data = yaml.load(raw_text, Loader=StrictSafeLoader)
    if not isinstance(data, dict):
        raise ValueError("DAG manifest root must be a mapping/object.")
    modules = data.get("modules")
    if not isinstance(modules, list) or not modules:
        raise ValueError("DAG manifest must contain a non-empty 'modules' list.")
    return data


def find_module(
    data: dict[str, Any],
    module_id: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Find a module by exact canonical ID, returning a hint on near misses."""
    available: list[str] = []
    for entry in data["modules"]:
        if isinstance(entry, dict) and isinstance(entry.get("id"), str):
            available.append(entry["id"])
            if entry["id"] == module_id:
                return entry, None

    hint: str | None = None
    loose = LOOSE_MODULE_ID_RE.fullmatch(module_id)
    if loose is not None:
        canonical = f"M{int(loose.group(1))}"
        if canonical in available:
            hint = f"Did you mean canonical ID '{canonical}'?"
    if hint is None:
        hint = f"Available module IDs: {', '.join(available)}"
    return None, hint


def validate_module_record(mod: dict[str, Any]) -> None:
    """Validate minimum fields required to scaffold a module safely."""
    required = (
        "id",
        "slug",
        "title",
        "depth",
        "tier",
        "hours",
        "prerequisites",
        "tracks",
        "deliverable",
        "mastery_gate",
    )
    missing = [key for key in required if key not in mod]
    if missing:
        raise ValueError(f"Module record missing required keys: {missing}")

    if not isinstance(mod["id"], str) or MODULE_ID_RE.fullmatch(mod["id"]) is None:
        raise ValueError(f"Invalid module id format: {mod['id']!r}")
    if not isinstance(mod["slug"], str) or SLUG_RE.fullmatch(mod["slug"]) is None:
        raise ValueError(f"Invalid module slug format: {mod['slug']!r}")
    if not isinstance(mod["title"], str) or not mod["title"].strip():
        raise ValueError(f"Module {mod['id']} has empty title.")
    if not isinstance(mod["depth"], int) or isinstance(mod["depth"], bool) or mod["depth"] < 0:
        raise ValueError(f"Module {mod['id']} has invalid depth: {mod['depth']!r}")
    if not isinstance(mod["hours"], dict) or "min" not in mod["hours"] or "max" not in mod["hours"]:
        raise ValueError(f"Module {mod['id']} has invalid hours object.")
    if (
        not isinstance(mod["prerequisites"], dict)
        or not isinstance(mod["prerequisites"].get("hard"), list)
        or not isinstance(mod["prerequisites"].get("soft"), list)
    ):
        raise ValueError(f"Module {mod['id']} has invalid prerequisites object.")
    if not isinstance(mod["tracks"], list):
        raise ValueError(f"Module {mod['id']} has invalid tracks list.")
    if (
        not isinstance(mod["deliverable"], dict)
        or not isinstance(mod["deliverable"].get("kind"), str)
        or not isinstance(mod["deliverable"].get("artifact"), str)
        or not isinstance(mod["deliverable"].get("stack"), list)
    ):
        raise ValueError(f"Module {mod['id']} has invalid deliverable object.")
    if not isinstance(mod["mastery_gate"], dict):
        raise ValueError(f"Module {mod['id']} has invalid mastery_gate object.")


def format_module_prefix(module_id: str) -> str:
    return f"M{int(module_id[1:]):02d}"


def format_module_dir_name(module_id: str, slug: str) -> str:
    return f"{format_module_prefix(module_id)}-{slug}"


def resolve_target_dir(modules_dir: Path, dir_name: str) -> Path:
    root = modules_dir.resolve()
    target = (modules_dir / dir_name).resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError(f"Refusing path traversal outside modules dir: {target}")
    return target


def collect_track_context(
    data: dict[str, Any],
    module_id: str,
) -> tuple[dict[str, Any], list[str]]:
    """Collect track prereq_overrides and optional_primer references for module_id."""
    overrides: dict[str, Any] = {}
    primer_in: list[str] = []
    tracks = data.get("tracks")
    if isinstance(tracks, dict):
        for tid, track in tracks.items():
            if not isinstance(track, dict):
                continue
            ov_map = track.get("prereq_overrides")
            if isinstance(ov_map, dict) and module_id in ov_map:
                overrides[tid] = ov_map[module_id]
            primers = track.get("optional_primers")
            if isinstance(primers, list) and module_id in primers:
                primer_in.append(tid)
    return overrides, primer_in


def _project_kind_label(mod: dict[str, Any]) -> str:
    kind = mod["deliverable"]["kind"]
    tier = mod["tier"]
    if tier == "capstone" or kind.startswith("capstone"):
        return "Capstone Project"
    if tier == "entry" or kind == "diagnostic":
        return "Entry Diagnostic"
    return "Mini Research Project"


def _build_module_yaml(
    data: dict[str, Any],
    mod: dict[str, Any],
    dir_name: str,
    test_filename: str,
) -> str:
    mid = mod["id"]
    exec_defaults = data.get("execution_defaults") if isinstance(data.get("execution_defaults"), dict) else {}
    overrides, primer_in = collect_track_context(data, mid)

    payload: dict[str, Any] = {
        "module_schema_version": "1.0.0",
        "curriculum_id": data.get("curriculum_id", "unknown"),
        "curriculum_schema_version": data.get("schema_version", "unknown"),
        "id": mid,
        "slug": mod["slug"],
        "directory": dir_name,
        "title": mod["title"],
        "depth": mod["depth"],
        "tier": mod["tier"],
        "status": "scaffolded",
        "hours": mod["hours"],
        "tracks": mod["tracks"],
    }
    if primer_in:
        payload["optional_primer_in_tracks"] = primer_in

    payload["prerequisites"] = mod["prerequisites"]
    payload["track_prereq_overrides"] = overrides
    payload["theory_gates"] = mod.get("theory_gates", [])
    payload["deliverable"] = mod["deliverable"]
    payload["mastery_gate"] = mod["mastery_gate"]
    payload["learning_objectives"] = [
        {
            "id": f"{mid}-LO1",
            "verb": "TODO",
            "statement": "TODO: measurable mathematical or theoretical objective.",
        },
        {
            "id": f"{mid}-LO2",
            "verb": "TODO",
            "statement": "TODO: measurable implementation or verification objective.",
        },
        {
            "id": f"{mid}-LO3",
            "verb": "TODO",
            "statement": "TODO: failure-mode, edge-case, or calibration objective.",
        },
    ]
    payload["runtime_limits"] = {
        "precision_policy": exec_defaults.get(
            "precision_policy",
            "TODO: specify float64 vs float32 policy",
        ),
        "reproducibility_policy": exec_defaults.get(
            "reproducibility",
            "explicit PRNG key splitting and deterministic fixtures",
        ),
        "max_notebook_runtime_seconds": 180,
        "max_test_suite_seconds": 120,
        "target_hardware": "cpu",
        "memory_limit_mb": 4096,
    }
    payload["artifacts"] = {
        "notes": "notes/",
        "workbooks": "workbooks/",
        "simulations": "simulations/",
        "mcqs": "assessments/mcqs.yaml",
        "short_answer": "assessments/short_answer.yaml",
        "rubric": "assessments/rubrics/default_rubric.yaml",
        "lab_starter": "labs/starter/",
        "tests": f"tests/{test_filename}",
        "project_brief": "mini_project/README.md",
        "report_template": "mini_project/report_template.md",
    }

    return _dump_yaml(
        payload,
        header_comments=[
            f"Scaffolded from curriculum/dag.yaml for {mid} ({mod['title']}).",
            "Single source of truth: update graph edges, hours, and gates in curriculum/dag.yaml first.",
            "Edit learning_objectives, runtime_limits, and status locally as content matures.",
        ],
    )


def _build_mcqs_yaml(mod: dict[str, Any], mastery_policy: dict[str, Any]) -> str:
    mid = mod["id"]
    pass_score = _first_not_none(
        mod["mastery_gate"].get("mcq_min_score"),
        mastery_policy.get("default_mcq_pass"),
        default=0.85,
    )
    payload: dict[str, Any] = {
        "module_id": mid,
        "schema_ref": "../../curriculum/schemas/mcq.schema.json",
        "status": "draft",
        "min_pass_score": pass_score,
        "items": [
            {
                "id": f"{mid}-MCQ-001",
                "status": "draft",
                "objective_ref": f"{mid}-LO1",
                "stem": f"TODO: write diagnostic MCQ stem for {mod['title']}.",
                "options": {
                    "A": {
                        "text": "TODO: correct option.",
                        "correct": True,
                        "misconception_id": None,
                        "feedback": "TODO: explain why this holds and note key assumptions.",
                    },
                    "B": {
                        "text": "TODO: distractor 1.",
                        "correct": False,
                        "misconception_id": f"{mid}-MISC-01",
                        "feedback": "TODO: name the misconception and point to the counterexample.",
                    },
                    "C": {
                        "text": "TODO: distractor 2.",
                        "correct": False,
                        "misconception_id": f"{mid}-MISC-02",
                        "feedback": "TODO: explain which hypothesis or edge case fails here.",
                    },
                    "D": {
                        "text": "TODO: distractor 3.",
                        "correct": False,
                        "misconception_id": f"{mid}-MISC-03",
                        "feedback": "TODO: clarify the boundary condition violated.",
                    },
                },
            }
        ],
    }
    return _dump_yaml(
        payload,
        header_comments=[
            f"Conceptual and diagnostic MCQ bank for {mid}.",
            "Every incorrect option must map to a named misconception_id with targeted feedback.",
        ],
    )


def _build_short_answer_yaml(mod: dict[str, Any], mastery_policy: dict[str, Any]) -> str:
    mid = mod["id"]
    gate = mod["mastery_gate"]
    rubric_min = _first_not_none(
        gate.get("short_answer_rubric_min"),
        gate.get("rubric_min_score"),
        mastery_policy.get("default_rubric_pass"),
        default=0.80,
    )
    proof_check = gate.get("required_proof_check")
    items: list[dict[str, Any]] = [
        {
            "id": f"{mid}-SA-001",
            "kind": "derivation_or_spot_the_flaw",
            "status": "draft",
            "objective_ref": f"{mid}-LO1",
            "prompt": f"TODO: author derivation or 'spot the flaw' prompt for {mod['title']}.",
            "rubric_ref": "assessments/rubrics/default_rubric.yaml",
            "required_proof_check": proof_check,
            "solution_location": "private-companion-repo",
            "key_elements": [
                "TODO: explicit assumptions (moment bounds, precision, stability, or regularity).",
                "TODO: step-by-step justification or counterexample.",
            ],
        }
    ]
    payload: dict[str, Any] = {
        "module_id": mid,
        "status": "draft",
        "min_rubric_score": rubric_min,
        "items": items,
    }
    return _dump_yaml(
        payload,
        header_comments=[
            f"Short-answer, proof, and estimator-failure prompts for {mid}.",
            "Keep full reference solutions in the separate private companion repository.",
        ],
    )


def _build_rubric_yaml(mod: dict[str, Any], mastery_policy: dict[str, Any]) -> str:
    mid = mod["id"]
    gate = mod["mastery_gate"]
    rubric_min = _first_not_none(
        gate.get("rubric_min_score"),
        gate.get("short_answer_rubric_min"),
        mastery_policy.get("default_rubric_pass"),
        default=0.80,
    )
    payload: dict[str, Any] = {
        "module_id": mid,
        "rubric_id": f"{mid}-default-rubric",
        "schema_ref": "../../../curriculum/schemas/rubric.schema.json",
        "status": "draft",
        "min_weighted_score": rubric_min,
        "required_reviews": gate.get("required_reviews", ["self_audit"]),
        "required_sections": gate.get("required_sections", []),
        "scale": {
            "0": "Missing, incorrect, or unsupported claims.",
            "1": "Partially correct with material mathematical, numerical, or assumption gaps.",
            "2": "Correct core result with minor omissions or incomplete edge-case checks.",
            "3": "Rigorous, reproducible, edge-case verified, and clearly documented.",
        },
        "criteria": [
            {
                "id": "mathematical_rigour",
                "weight": 0.35,
                "description": "Assumptions, edge cases, and derivations or proof sketches are stated accurately.",
            },
            {
                "id": "numerical_and_code_correctness",
                "weight": 0.30,
                "description": "Implementation passes automated checks, precision guards, and gradient/convergence tests.",
            },
            {
                "id": "uncertainty_and_failure_audit",
                "weight": 0.20,
                "description": "Identifies regime breakdowns, bias/variance trade-offs, and limitations explicitly.",
            },
            {
                "id": "reproducibility_and_clarity",
                "weight": 0.15,
                "description": "Deterministic seeding, clean module layout, and concise technical exposition.",
            },
        ],
    }
    return _dump_yaml(
        payload,
        header_comments=[
            f"Default self/peer grading rubric for {mid}.",
            "Criterion weights should sum to 1.0.",
        ],
    )


def _build_module_readme(mod: dict[str, Any], dir_name: str, test_filename: str) -> str:
    mid = mod["id"]
    hard = ", ".join(mod["prerequisites"]["hard"]) or "None"
    soft_entries = mod["prerequisites"]["soft"]
    soft = (
        ", ".join(f"{e['id']} ({e['relation']})" for e in soft_entries)
        if soft_entries
        else "None"
    )
    hours = f"{mod['hours']['min']}–{mod['hours']['max']} hrs"
    stack = ", ".join(mod["deliverable"]["stack"])
    project_label = _project_kind_label(mod)

    return "\n".join(
        [
            f"# {mid}: {mod['title']}",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| **Directory** | `{dir_name}` |",
            f"| **Depth / Tier** | Depth `{mod['depth']}` / `{mod['tier']}` |",
            f"| **Estimated Hours** | {hours} |",
            f"| **Tracks** | `{', '.join(mod['tracks'])}` |",
            f"| **Hard Prerequisites** | {hard} |",
            f"| **Soft / Corequisite Links** | {soft} |",
            f"| **Deliverable Kind** | `{mod['deliverable']['kind']}` |",
            f"| **Stack** | `{stack}` |",
            "",
            "## Deliverable",
            "",
            mod["deliverable"]["artifact"],
            "",
            "## Directory Layout",
            "",
            "- `module.yaml` — Local module metadata, objectives, runtime limits, and artifact paths.",
            "- `notes/` — Derivations, proofs, edge cases, and failure-mode walk-throughs.",
            "- `workbooks/` — Interactive notebooks (worked-example fading and parameter sweeps).",
            "- `simulations/` — Standalone visual or interactive simulation scripts.",
            "- `assessments/` — Distractor-mapped MCQs, short-answer prompts, and grading rubrics.",
            "- `labs/starter/` — Learner-facing code stubs (keep solutions in the private companion repo).",
            f"- `tests/{test_filename}` — Automated unit, gradient, convergence, and calibration checks.",
            f"- `mini_project/` — {project_label} brief and report template.",
            "",
            "> Canonical prerequisites, hours, and mastery gates live in `curriculum/dag.yaml`.",
            "",
        ]
    )


def _build_notes_readme(mod: dict[str, Any]) -> str:
    theory_gates = mod.get("theory_gates", [])
    gate_lines = (
        [f"- [ ] `{gate}`" for gate in theory_gates]
        if theory_gates
        else ["- [ ] TODO: add core theorems, lemmas, or proof sketches."]
    )
    return "\n".join(
        [
            f"# {mod['id']} Notes — {mod['title']}",
            "",
            "Author derivations, proofs, numerical failure modes, and literature references here.",
            "",
            "## Suggested Sections",
            "",
            "1. `01-overview-and-notation.md` — Motivation, symbols, and assumptions.",
            "2. `02-theory-and-proofs.md` — Core definitions, proofs/proof sketches, and edge cases.",
            "3. `03-failure-modes-and-numerics.md` — Regime breakdowns, conditioning, and precision pitfalls.",
            "4. `04-references.md` — Primary papers, docs, and BibTeX keys from `resources/bibliography.bib`.",
            "",
            "## Theory Gates (from `dag.yaml`)",
            "",
            *gate_lines,
            "",
        ]
    )


def _build_workbooks_readme(mod: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"# {mod['id']} Workbooks",
            "",
            f"Interactive notebooks for **{mod['title']}** (e.g., Marimo or Quarto/Jupyter).",
            "",
            "## Design Checklist",
            "",
            "- [ ] Start with a worked example, fade scaffolding across exercises, and include inline concept checks.",
            "- [ ] Expose 1–3 parameter-sweep controls highlighting regime transitions or failure boundaries.",
            "- [ ] Document deterministic PRNG seeding and `float64` vs. `float32` precision choices.",
            "- [ ] Respect `runtime_limits.max_notebook_runtime_seconds` in `module.yaml`.",
            "",
        ]
    )


def _build_simulations_readme(mod: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"# {mod['id']} Simulations",
            "",
            f"Standalone visual/interactive simulation scripts supporting **{mod['title']}**.",
            "",
            "- Keep simulation kernels pure and reproducible (explicit seed arguments, no hidden global state).",
            "- Separate numerical engine code from plotting/UI wrappers so tests can import kernels directly.",
            "",
        ]
    )


def _build_lab_readme(mod: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"# {mod['id']} Starter Lab",
            "",
            f"Deliverable: {mod['deliverable']['artifact']}",
            "",
            "- Edit `lab_stub.py` (or add helper modules under `labs/starter/`).",
            "- Do **not** commit reference solutions inside this repository; store solutions and hidden grading fixtures in the private companion repository.",
            "",
        ]
    )


def _build_lab_stub_py(mod: dict[str, Any]) -> str:
    mid = mod["id"]
    stack_str = ", ".join(mod["deliverable"]["stack"])
    return "\n".join(
        [
            '"""Learner-facing starter stub for ' + f"{mid}: {mod['title']}" + '."""',
            "",
            "from __future__ import annotations",
            "",
            "# Target stack: " + stack_str,
            "# Deliverable: " + mod["deliverable"]["artifact"].replace("\n", " "),
            "#",
            "# Guidelines:",
            "# - Keep numerical functions pure and seed PRNG state explicitly.",
            "# - Guard precision explicitly (float64 for inversion, stiff ODEs, and convergence tests).",
            "",
            "",
            "def run_experiment(seed: int = 0) -> dict[str, object]:",
            '    """Entry point for the module lab deliverable.',
            "",
            "    Args:",
            "        seed: Explicit integer seed for deterministic PRNG initialization.",
            "",
            "    Returns:",
            "        Dictionary of metrics, diagnostics, and verification artifacts.",
            '    """',
            f"    raise NotImplementedError({f'TODO: implement {mid} lab deliverable'!r})",
            "",
        ]
    )


def _build_test_stub_py(mod: dict[str, Any]) -> str:
    mid = mod["id"]
    gate = mod["mastery_gate"]
    raw_checks: list[str] = []
    for key in ("automated_tests", "coding_checks"):
        vals = gate.get(key)
        if isinstance(vals, list):
            for item in vals:
                if isinstance(item, str) and item not in raw_checks:
                    raw_checks.append(item)

    if not raw_checks:
        raw_checks = ["module_contract_placeholder"]

    seen: set[str] = set()
    lines: list[str] = [
        '"""Automated verification stub for ' + f"{mid}: {mod['title']}" + '."""',
        "",
        "from __future__ import annotations",
        "",
        "import pytest",
        "",
    ]

    for check in raw_checks:
        func_name = _to_test_func_name(check, seen)
        skip_reason = f"Scaffold stub for {mid} check '{check}'; implement after lab starter."
        not_impl_msg = f"TODO: implement {mid} check '{check}'"
        lines.extend(
            [
                "",
                f"@pytest.mark.skip(reason={skip_reason!r})",
                f"def {func_name}() -> None:",
                f"    raise NotImplementedError({not_impl_msg!r})",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def _build_project_docs(mod: dict[str, Any]) -> tuple[str, str]:
    mid = mod["id"]
    label = _project_kind_label(mod)
    gate = mod["mastery_gate"]
    req_sections = gate.get("required_sections") or [
        "problem_statement_and_hypotheses",
        "mathematical_and_numerical_setup",
        "experimental_design_and_reproducibility",
        "results_and_calibration_audit",
        "limitations_and_negative_results",
    ]

    readme_lines = [
        f"# {mid} {label} Brief — {mod['title']}",
        "",
        f"## Scope ({mod['deliverable']['kind']})",
        "",
        mod["deliverable"]["artifact"],
        "",
        "## Deliverables",
        "",
        "- [ ] Reproducible code and seeded configuration.",
        "- [ ] Passing verification tests (`tests/`).",
        "- [ ] Completed report using `report_template.md`.",
        "- [ ] Self-audit scored against `../assessments/rubrics/default_rubric.yaml`.",
        "",
    ]
    if gate.get("required_reviews"):
        readme_lines.extend(
            [
                "## Required Reviews",
                "",
                *[f"- `{review}`" for review in gate["required_reviews"]],
                "",
            ]
        )

    report_lines = [
        f"# {mid} {label} Report",
        "",
        f"**Module:** {mid} — {mod['title']}  ",
        "**Author:** TODO  ",
        "**Commit / Seed / Hardware:** TODO  ",
        "",
    ]
    for idx, section in enumerate(req_sections, start=1):
        heading = section.replace("_", " ").title()
        report_lines.extend(
            [
                f"## {idx}. {heading}",
                "",
                f"TODO: populate `{section}` with verified derivations, figures, and diagnostics.",
                "",
            ]
        )

    return "\n".join(readme_lines), "\n".join(report_lines)


def build_scaffold_plan(
    data: dict[str, Any],
    mod: dict[str, Any],
    dir_name: str,
) -> dict[Path, str]:
    """Return mapping of relative file paths -> generated UTF-8 contents."""
    mastery_policy = (
        data.get("mastery_policy") if isinstance(data.get("mastery_policy"), dict) else {}
    )
    prefix = format_module_prefix(mod["id"])
    test_filename = f"test_{prefix.lower()}.py"
    project_readme, report_template = _build_project_docs(mod)

    return {
        Path("README.md"): _build_module_readme(mod, dir_name, test_filename),
        Path("module.yaml"): _build_module_yaml(data, mod, dir_name, test_filename),
        Path("notes/README.md"): _build_notes_readme(mod),
        Path("workbooks/README.md"): _build_workbooks_readme(mod),
        Path("simulations/README.md"): _build_simulations_readme(mod),
        Path("assessments/mcqs.yaml"): _build_mcqs_yaml(mod, mastery_policy),
        Path("assessments/short_answer.yaml"): _build_short_answer_yaml(mod, mastery_policy),
        Path("assessments/rubrics/default_rubric.yaml"): _build_rubric_yaml(mod, mastery_policy),
        Path("labs/starter/README.md"): _build_lab_readme(mod),
        Path("labs/starter/lab_stub.py"): _build_lab_stub_py(mod),
        Path(f"tests/{test_filename}"): _build_test_stub_py(mod),
        Path("mini_project/README.md"): project_readme,
        Path("mini_project/report_template.md"): report_template,
    }


def warn_slug_drift(modules_dir: Path, prefix: str, expected_dir_name: str) -> None:
    if not modules_dir.exists():
        return
    for entry in sorted(modules_dir.iterdir()):
        if entry.is_dir() and entry.name.startswith(f"{prefix}-") and entry.name != expected_dir_name:
            print(
                f"WARN: Found existing directory '{entry.name}' with prefix '{prefix}-' "
                f"(expected '{expected_dir_name}' from DAG slug).",
                file=sys.stderr,
            )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scaffold a standardized module skeleton from curriculum/dag.yaml."
    )
    parser.add_argument(
        "--module-id",
        required=True,
        help="Canonical module ID from curriculum/dag.yaml (e.g., M0, M9, M13).",
    )
    parser.add_argument(
        "--dag",
        type=Path,
        default=Path("curriculum/dag.yaml"),
        help="Path to DAG manifest YAML or compiled JSON (default: curriculum/dag.yaml).",
    )
    parser.add_argument(
        "--modules-dir",
        type=Path,
        default=Path("modules"),
        help="Parent directory for scaffolded modules (default: modules).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview planned files without creating directories or writing files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing managed skeleton files (preserves unrelated files).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    module_id = args.module_id.strip()

    try:
        data = load_manifest(args.dag)
    except (OSError, json.JSONDecodeError, yaml.YAMLError, ValueError) as exc:
        print(f"FATAL: Failed to load DAG manifest '{args.dag}': {exc}", file=sys.stderr)
        return 2

    mod, hint = find_module(data, module_id)
    if mod is None:
        print(f"FAIL: Module ID '{module_id}' not found in '{args.dag}'. {hint}", file=sys.stderr)
        return 1

    try:
        validate_module_record(mod)
        dir_name = format_module_dir_name(mod["id"], mod["slug"])
        target_dir = resolve_target_dir(args.modules_dir, dir_name)
    except ValueError as exc:
        print(f"FATAL: Invalid module record or target path: {exc}", file=sys.stderr)
        return 2

    prefix = format_module_prefix(mod["id"])
    warn_slug_drift(args.modules_dir, prefix, dir_name)

    plan = build_scaffold_plan(data, mod, dir_name)
    creates: list[Path] = []
    overwrites: list[Path] = []
    conflicts: list[Path] = []

    for rel_path in sorted(plan.keys()):
        dest = target_dir / rel_path
        if dest.exists():
            if args.force:
                overwrites.append(rel_path)
            else:
                conflicts.append(rel_path)
        else:
            creates.append(rel_path)

    mode_tag = "[DRY-RUN] " if args.dry_run else ""
    print(f"{mode_tag}Target: {target_dir} ({mod['id']}: {mod['title']})")
    for rel_path in sorted(plan.keys()):
        if rel_path in conflicts:
            status = "CONFLICT"
        elif rel_path in overwrites:
            status = "OVERWRITE"
        else:
            status = "CREATE"
        print(f"  {mode_tag}[{status}] {dir_name}/{rel_path.as_posix()}")

    if conflicts:
        print(
            f"FAIL: {len(conflicts)} managed file(s) already exist under '{target_dir}'. "
            "No files were modified. Re-run with --force to overwrite managed skeleton files "
            "(unrelated custom files are preserved).",
            file=sys.stderr,
        )
        return 1

    if args.dry_run:
        print(
            f"DRY-RUN COMPLETE: {len(creates)} to create, {len(overwrites)} to overwrite "
            "(no directories or files written)."
        )
        return 0

    for rel_path, content in sorted(plan.items()):
        dest = target_dir / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)

    print(
        f"SCAFFOLD COMPLETE: {len(creates)} created, {len(overwrites)} overwritten -> {target_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())