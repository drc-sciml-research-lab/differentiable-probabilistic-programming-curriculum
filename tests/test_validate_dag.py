"""Unit and CLI integration tests for scripts/validate_dag.py."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "validate_dag.py"
SCHEMA_PATH = REPO_ROOT / "curriculum" / "schemas" / "dag.schema.json"
REAL_DAG_YAML = REPO_ROOT / "curriculum" / "dag.yaml"


def _load_validator_module() -> Any:
    """Load scripts/validate_dag.py dynamically (scripts/ need not be a package)."""
    module_name = "validate_dag_under_test"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register before exec_module so @dataclass resolves cls.__module__ on Python 3.10+.
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def validator() -> Any:
    return _load_validator_module()


def _make_module(
    mid: str,
    slug: str,
    title: str,
    depth: int,
    tier: str,
    hours: tuple[int, int],
    hard: list[str],
    soft: list[dict[str, str]],
    tracks: list[str],
    kind: str = "jax_lab",
) -> dict[str, Any]:
    return {
        "id": mid,
        "slug": slug,
        "title": title,
        "depth": depth,
        "tier": tier,
        "hours": {"min": hours[0], "max": hours[1]},
        "prerequisites": {"hard": hard, "soft": soft},
        "tracks": tracks,
        "deliverable": {
            "kind": kind,
            "artifact": f"Synthetic deliverable for {mid}",
            "stack": ["jax"],
        },
        "mastery_gate": {
            "mcq_min_score": 0.85,
            "automated_tests": [f"{slug}_sanity"],
        },
    }


def build_valid_manifest() -> dict[str, Any]:
    """Return a valid 6-module synthetic manifest exercising all DAG features.

    Topology (hard edges):
      depth 0: M0 (2-4h)
      depth 1: M1 (10-12h) <- M0,  M2 (8-10h) <- M0
      depth 2: M3 (12-16h) <- M1
      depth 3: M4 (20-24h) <- M2, M3;  M5 (22-28h) <- M3

    Soft edges:
      M1 -> M2 (same depth 1, corequisite)
      M2 -> M3 (forward depth 1 -> 2, recommended_prior)

    Hour rollups:
      full_research core (M0..M3): min=32, max=42
        single capstone (M4 or M5): min=52, max=70
        both capstones (M4 and M5): min=74, max=94
      track_a (M0, M1, M3, M4): min=44, max=56
      track_b (M0, M2, M4, M5): min=52, max=66
      foundations_micro (M0, M1, M2): min=20, max=26
    """
    return {
        "schema_version": "1.0.0",
        "curriculum_id": "synthetic-dpp-test",
        "title": "Synthetic DPP Curriculum Manifest",
        "status": "draft",
        "canonical_format": "yaml",
        "compiled_json_artifact": "curriculum/dag.json",
        "notation": {
            "alpha": "Levy stability index in (0, 2]",
            "H": "Self-similarity exponent in (0, 1)",
        },
        "execution_defaults": {
            "stack": ["jax", "equinox"],
            "precision_policy": "float64 for numerical checks",
            "reproducibility": "explicit PRNG splitting",
        },
        "hour_estimation_assumptions": "Assumes Python and undergraduate math fluency.",
        "mastery_policy": {
            "default_mcq_pass": 0.85,
            "default_rubric_pass": 0.80,
            "default_automated_tests": "100% pass",
            "bypass_rule": "Diagnostic waives readings only.",
        },
        "certificate_tiers": [
            {
                "id": "foundations_micro",
                "title": "Foundations Micro-Credential",
                "credential_standard": "Open Badges 3.0",
                "required_modules": ["M0", "M1", "M2"],
                "capstone_rule": "none",
                "estimated_hours": {"min": 20, "max": 26},
                "verification_mode": "local_sha256_manifest",
            },
            {
                "id": "practitioner_a",
                "title": "Applied Practitioner — Track A",
                "credential_standard": "Open Badges 3.0",
                "track_id": "track_a",
                "required_modules": ["M0", "M1", "M3"],
                "capstone_rule": "must_pass:M4",
                "estimated_hours": {"min": 44, "max": 56},
                "verification_mode": "local_sha256_manifest",
            },
            {
                "id": "research_fellow",
                "title": "Research Fellow",
                "credential_standard": "Open Badges 3.0",
                "track_id": "full_research",
                "required_modules": ["M0", "M1", "M2", "M3"],
                "capstone_rule": "at_least_one_of:M4,M5",
                "optional_endorsements": [
                    {
                        "id": "dual_capstone",
                        "rule": "all_of:M4,M5",
                        "total_estimated_hours": {"min": 74, "max": 94},
                    }
                ],
                "estimated_hours": {"min": 52, "max": 70},
                "verification_mode": "local_sha256_manifest",
            },
        ],
        "tracks": {
            "full_research": {
                "title": "Full Research Track",
                "modules": ["M0", "M1", "M2", "M3", "M4", "M5"],
                "required_core": ["M0", "M1", "M2", "M3"],
                "capstone_choice": ["M4", "M5"],
                "estimated_hours_single_capstone": {"min": 52, "max": 70},
                "estimated_hours_both_capstones": {"min": 74, "max": 94},
                "prereq_overrides": {},
            },
            "track_a": {
                "title": "Track A (Artifact Override)",
                "modules": ["M0", "M1", "M3", "M4"],
                "optional_primers": ["M2"],
                "estimated_hours": {"min": 44, "max": 56},
                "prereq_overrides": {
                    "M4": {
                        "waived_hard": ["M2"],
                        "replaced_by_artifact": "primer:M2_quickstart",
                    }
                },
            },
            "track_b": {
                "title": "Track B (Hard-Edge Override)",
                "modules": ["M0", "M2", "M4", "M5"],
                "estimated_hours": {"min": 52, "max": 66},
                "prereq_overrides": {
                    "M4": {
                        "waived_hard": ["M3"],
                        "replaced_by_artifact": "primer:M3_quickstart",
                    },
                    "M5": {
                        "waived_hard": ["M3"],
                        "replaced_by_hard": ["M2"],
                        "note": "Track B routes M5 directly from M2.",
                    },
                },
            },
        },
        "modules": [
            _make_module(
                "M0",
                "entry-diagnostic",
                "Entry Diagnostic",
                depth=0,
                tier="entry",
                hours=(2, 4),
                hard=[],
                soft=[],
                tracks=["full_research", "track_a", "track_b"],
                kind="diagnostic",
            ),
            _make_module(
                "M1",
                "measure-lp",
                "Measure & L^p Foundations",
                depth=1,
                tier="foundations",
                hours=(10, 12),
                hard=["M0"],
                soft=[],
                tracks=["full_research", "track_a"],
            ),
            _make_module(
                "M2",
                "jax-autodiff",
                "JAX & Autodiff",
                depth=1,
                tier="foundations",
                hours=(8, 10),
                hard=["M0"],
                soft=[
                    {
                        "id": "M1",
                        "relation": "corequisite",
                        "rationale": "Parallel depth-1 foundational track.",
                    }
                ],
                tracks=["full_research", "track_b"],
            ),
            _make_module(
                "M3",
                "besov-regularity",
                "Functional Analysis & Besov Spaces",
                depth=2,
                tier="core_theory",
                hours=(12, 16),
                hard=["M1"],
                soft=[
                    {
                        "id": "M2",
                        "relation": "recommended_prior",
                        "rationale": "Optional cross-track computational fluency.",
                    }
                ],
                tracks=["full_research", "track_a"],
            ),
            _make_module(
                "M4",
                "capstone-a",
                "Capstone A: Dynamics Engine",
                depth=3,
                tier="capstone",
                hours=(20, 24),
                hard=["M2", "M3"],
                soft=[],
                tracks=["full_research", "track_a", "track_b"],
                kind="capstone_package_and_paper",
            ),
            _make_module(
                "M5",
                "capstone-b",
                "Capstone B: Dependency Atlas",
                depth=3,
                tier="capstone",
                hours=(22, 28),
                hard=["M3"],
                soft=[],
                tracks=["full_research", "track_b"],
                kind="capstone_monograph",
            ),
        ],
    }


@pytest.fixture
def valid_manifest() -> dict[str, Any]:
    return build_valid_manifest()


def _write_yaml(path: Path, data: dict[str, Any]) -> Path:
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def _invoke(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    yaml_path: Path,
    out_path: Path,
    *flags: str,
    schema_path: Path = SCHEMA_PATH,
) -> tuple[int, str, str]:
    rc = validator.main(
        [
            "--yaml",
            str(yaml_path),
            "--schema",
            str(schema_path),
            "--out",
            str(out_path),
            *flags,
        ]
    )
    captured = capsys.readouterr()
    return rc, captured.out, captured.err


def _module_by_id(manifest: dict[str, Any], mid: str) -> dict[str, Any]:
    for mod in manifest["modules"]:
        if mod["id"] == mid:
            return mod
    raise KeyError(mid)


# ---------------------------------------------------------------------------
# Passing manifests, compilation, and CLI smoke tests
# ---------------------------------------------------------------------------


def test_valid_manifest_compiles_and_passes_strict(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)
    out_path = tmp_path / "out" / "dag.json"

    rc, stdout, stderr = _invoke(validator, capsys, yaml_path, out_path, "--strict")

    assert rc == 0, stderr
    assert "PASS: 6/6 invariants valid (6 modules, 3 tracks, 3 tiers)" in stdout
    assert stderr == ""
    assert out_path.exists()

    raw_bytes = out_path.read_bytes()
    assert b"\r\n" not in raw_bytes
    assert raw_bytes.endswith(b"\n")

    compiled = json.loads(raw_bytes.decode("utf-8"))
    assert compiled == valid_manifest


def test_check_only_does_not_write_output(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)
    out_path = tmp_path / "dag.json"

    rc, stdout, stderr = _invoke(
        validator, capsys, yaml_path, out_path, "--check-only", "--strict"
    )

    assert rc == 0, stderr
    assert "check-only (no file written)" in stdout
    assert not out_path.exists()


def test_cli_subprocess_entrypoint_smoke(
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)
    out_path = tmp_path / "dag.json"

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--yaml",
            str(yaml_path),
            "--schema",
            str(SCHEMA_PATH),
            "--out",
            str(out_path),
            "--strict",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    assert "PASS: 6/6 invariants valid" in proc.stdout
    assert out_path.exists()


def test_real_repo_dag_yaml_if_present(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    if not REAL_DAG_YAML.exists():
        pytest.skip("curriculum/dag.yaml is not present in this checkout yet.")
    rc, _, stderr = _invoke(
        validator, capsys, REAL_DAG_YAML, tmp_path / "dag.json", "--check-only", "--strict"
    )
    assert rc == 0, stderr


def test_expected_rule_hours_does_not_double_count(validator: Any) -> None:
    modules_by_id = {m["id"]: m for m in build_valid_manifest()["modules"]}

    # M4 already listed in required_modules must not be counted twice.
    assert validator._expected_rule_hours(["M0", "M4"], "must_pass:M4", modules_by_id) == (22, 28)
    assert validator._expected_rule_hours(["M0", "M4"], "all_of:M4,M5", modules_by_id) == (44, 56)
    assert validator._expected_rule_hours(["M0", "M4"], "at_least_one_of:M4", modules_by_id) == (
        22,
        28,
    )
    assert validator._expected_rule_hours(["M0", "M4"], "at_least_one_of:M4,M5", modules_by_id) == (
        44,
        56,
    )


# ---------------------------------------------------------------------------
# Invariant 1: Acyclicity (hard, hard + recommended_prior, effective track)
# ---------------------------------------------------------------------------


def test_i1_global_hard_cycle_detected(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    # M0 -> M1 -> M3 -> M0
    _module_by_id(valid_manifest, "M0")["prerequisites"]["hard"].append("M3")
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)

    rc, _, stderr = _invoke(validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only")

    assert rc == 1
    assert "FAIL [I1_ACYCLIC]" in stderr
    assert "global hard prerequisite graph" in stderr
    assert "FAIL [I2_DEPTH]" in stderr
    assert "Skipped exact depth computation" in stderr


def test_i1_soft_recommended_prior_cycle_detected(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    # Hard M1 -> M3 -> M4 plus recommended_prior M4 -> M1 forms a soft-edge cycle.
    _module_by_id(valid_manifest, "M1")["prerequisites"]["soft"].append(
        {"id": "M4", "relation": "recommended_prior", "rationale": "Back edge cycle."}
    )
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)

    rc, _, stderr = _invoke(validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only")

    assert rc == 1
    assert "FAIL [I1_ACYCLIC]" in stderr
    assert "hard + recommended_prior graph" in stderr


def test_i1_effective_track_override_cycle_detected(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    # Global DAG stays acyclic; in track_b, M2 <-> M5 becomes cyclic via override.
    valid_manifest["tracks"]["track_b"]["prereq_overrides"]["M2"] = {
        "waived_hard": ["M0"],
        "replaced_by_hard": ["M5"],
    }
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)

    rc, _, stderr = _invoke(validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only")

    assert rc == 1
    assert "FAIL [I1_ACYCLIC]" in stderr
    assert "effective track graph 'track_b'" in stderr
    assert "global hard prerequisite graph" not in stderr


# ---------------------------------------------------------------------------
# Invariant 2: Depth exactness and soft-edge relation discipline
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mid", "bad_depth", "expected_depth"),
    [
        ("M0", 1, 0),
        ("M3", 5, 2),
        ("M4", 2, 3),
    ],
)
def test_i2_depth_mismatch(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
    mid: str,
    bad_depth: int,
    expected_depth: int,
) -> None:
    _module_by_id(valid_manifest, mid)["depth"] = bad_depth
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)

    rc, _, stderr = _invoke(validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only")

    assert rc == 1
    assert f"FAIL [I2_DEPTH]: {mid}: declared depth {bad_depth} != expected {expected_depth}" in stderr


def test_i2_same_depth_recommended_prior_rejected(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    # M1 (depth 1) -> M2 (depth 1) must be labeled corequisite.
    _module_by_id(valid_manifest, "M2")["prerequisites"]["soft"][0]["relation"] = (
        "recommended_prior"
    )
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)

    rc, _, stderr = _invoke(validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only")

    assert rc == 1
    assert "FAIL [I2_DEPTH]" in stderr
    assert "must declare relation='corequisite'" in stderr


def test_i2_forward_corequisite_warns_and_fails_only_in_strict(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    # M0 (depth 0) -> M3 (depth 2) marked corequisite triggers a warning.
    _module_by_id(valid_manifest, "M3")["prerequisites"]["soft"].append(
        {"id": "M0", "relation": "corequisite", "rationale": "Mislabelled forward edge."}
    )
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)

    rc_normal, _, stderr_normal = _invoke(
        validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only"
    )
    assert rc_normal == 0
    assert "WARN [I2_DEPTH]" in stderr_normal

    rc_strict, _, stderr_strict = _invoke(
        validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only", "--strict"
    )
    assert rc_strict == 1
    assert "WARN [I2_DEPTH]" in stderr_strict


# ---------------------------------------------------------------------------
# Invariant 3: Closed track subgraphs
# ---------------------------------------------------------------------------


def test_i3_unclosed_track_missing_override(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    # Removing M4's override leaves global hard prereq M2 outside track_a.
    del valid_manifest["tracks"]["track_a"]["prereq_overrides"]["M4"]
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)

    rc, _, stderr = _invoke(validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only")

    assert rc == 1
    assert "FAIL [I3_CLOSED_TRACK]" in stderr
    assert "tracks.track_a.M4" in stderr
    assert "['M2']" in stderr


def test_i3_replaced_by_hard_outside_track_rejected(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    # M1 is not in track_b.modules.
    valid_manifest["tracks"]["track_b"]["prereq_overrides"]["M5"]["replaced_by_hard"] = ["M1"]
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)

    rc, _, stderr = _invoke(validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only")

    assert rc == 1
    assert "FAIL [I3_CLOSED_TRACK]" in stderr
    assert "replaced_by_hard targets ['M1'] lie outside track" in stderr


# ---------------------------------------------------------------------------
# Invariant 4: Hour rollups and ordering
# ---------------------------------------------------------------------------


def test_i4_module_hours_min_gt_max(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    _module_by_id(valid_manifest, "M1")["hours"] = {"min": 15, "max": 10}
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)

    rc, _, stderr = _invoke(validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only")

    assert rc == 1
    assert "FAIL [I4_HOURS]: modules.M1: hours.min (15) exceeds hours.max (10)" in stderr


def test_i4_track_estimated_hours_mismatch(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    valid_manifest["tracks"]["track_a"]["estimated_hours"] = {"min": 45, "max": 56}
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)

    rc, _, stderr = _invoke(validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only")

    assert rc == 1
    assert "FAIL [I4_HOURS]: tracks.track_a.estimated_hours" in stderr
    assert "(45, 56) != sum (44, 56)" in stderr


def test_i4_single_and_both_capstone_rollups_mismatch(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    full = valid_manifest["tracks"]["full_research"]
    full["estimated_hours_single_capstone"] = {"min": 52, "max": 71}
    full["estimated_hours_both_capstones"] = {"min": 75, "max": 94}
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)

    rc, _, stderr = _invoke(validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only")

    assert rc == 1
    assert "tracks.full_research.estimated_hours_single_capstone" in stderr
    assert "tracks.full_research.estimated_hours_both_capstones" in stderr


def test_i4_both_capstones_requires_exactly_two_choices(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    # Reduce full_research to a single capstone while retaining estimated_hours_both_capstones.
    full = valid_manifest["tracks"]["full_research"]
    full["modules"] = ["M0", "M1", "M2", "M3", "M4"]
    full["capstone_choice"] = ["M4"]
    full["estimated_hours_single_capstone"] = {"min": 52, "max": 66}
    _module_by_id(valid_manifest, "M5")["tracks"] = ["track_b"]
    fellow = next(t for t in valid_manifest["certificate_tiers"] if t["id"] == "research_fellow")
    fellow["capstone_rule"] = "at_least_one_of:M4"
    fellow["estimated_hours"] = {"min": 52, "max": 66}
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)

    rc, _, stderr = _invoke(validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only")

    assert rc == 1
    assert "requires exactly 2 capstone_choice entries (got 1)" in stderr


def test_i4_certificate_tier_and_endorsement_hours_mismatch(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    micro = next(t for t in valid_manifest["certificate_tiers"] if t["id"] == "foundations_micro")
    micro["estimated_hours"] = {"min": 21, "max": 26}
    fellow = next(t for t in valid_manifest["certificate_tiers"] if t["id"] == "research_fellow")
    fellow["optional_endorsements"][0]["total_estimated_hours"] = {"min": 74, "max": 99}
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)

    rc, _, stderr = _invoke(validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only")

    assert rc == 1
    assert "certificate_tiers.foundations_micro.estimated_hours" in stderr
    assert "certificate_tiers.research_fellow.optional_endorsements.dual_capstone" in stderr


# ---------------------------------------------------------------------------
# Invariant 5: Cross-references, uniqueness, collisions & bidirectional links
# ---------------------------------------------------------------------------


def test_i5_dangling_hard_and_soft_prerequisites(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    _module_by_id(valid_manifest, "M3")["prerequisites"]["hard"].append("M99")
    _module_by_id(valid_manifest, "M3")["prerequisites"]["soft"].append(
        {"id": "M98", "relation": "recommended_prior", "rationale": "Missing node."}
    )
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)

    rc, _, stderr = _invoke(validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only")

    assert rc == 1
    assert "FAIL [I5_XREF]: M3: unknown hard prerequisite 'M99'" in stderr
    assert "FAIL [I5_XREF]: M3: unknown soft prerequisite 'M98'" in stderr


def test_i5_duplicate_module_id_and_slug(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    dup_id = copy.deepcopy(_module_by_id(valid_manifest, "M1"))
    dup_id["title"] = "Duplicate ID Copy"
    valid_manifest["modules"].append(dup_id)

    dup_slug = _make_module(
        "M6",
        "jax-autodiff",  # collides with M2
        "Slug Collision Module",
        depth=1,
        tier="foundations",
        hours=(2, 4),
        hard=["M0"],
        soft=[],
        tracks=["full_research"],
    )
    valid_manifest["modules"].append(dup_slug)
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)

    rc, _, stderr = _invoke(validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only")

    assert rc == 1
    assert "FAIL [I5_XREF]: Duplicate module id 'M1'" in stderr
    assert "FAIL [I5_XREF]: Duplicate module slug 'jax-autodiff'" in stderr


def test_i5_self_loops_and_hard_soft_collision(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    m1 = _module_by_id(valid_manifest, "M1")
    m1["prerequisites"]["hard"].append("M1")
    m1["prerequisites"]["soft"].append(
        {"id": "M1", "relation": "corequisite", "rationale": "Self soft loop."}
    )
    m1["prerequisites"]["soft"].append(
        {"id": "M0", "relation": "recommended_prior", "rationale": "Collides with hard M0."}
    )
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)

    rc, _, stderr = _invoke(validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only")

    assert rc == 1
    assert "FAIL [I5_XREF]: M1: self-loop in prerequisites.hard" in stderr
    assert "FAIL [I5_XREF]: M1: self-loop in prerequisites.soft" in stderr
    assert "FAIL [I5_XREF]: M1: 'M0' appears in both hard and soft prerequisites" in stderr


def test_i5_bidirectional_track_membership_mismatch(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    # M1 lists track_b, while track_b.modules omits M1.
    _module_by_id(valid_manifest, "M1")["tracks"].append("track_b")
    # track_a.modules lists M3, while M3.tracks omits track_a.
    _module_by_id(valid_manifest, "M3")["tracks"].remove("track_a")
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)

    rc, _, stderr = _invoke(validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only")

    assert rc == 1
    assert "M1: lists track 'track_b', but 'M1' is missing from tracks.track_b.modules" in stderr
    assert "tracks.track_a.modules includes 'M3', but 'track_a' is missing from M3.tracks" in stderr


def test_i5_invalid_overrides_and_tier_alignment(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    # Optional primer already inside track_a.modules
    valid_manifest["tracks"]["track_a"]["optional_primers"] = ["M1"]
    # Waiving M0 which is not a hard prereq of M4, plus waived/replaced collision
    valid_manifest["tracks"]["track_a"]["prereq_overrides"]["M4"] = {
        "waived_hard": ["M0", "M2"],
        "replaced_by_hard": ["M2"],
    }
    # Override target outside track_a
    valid_manifest["tracks"]["track_a"]["prereq_overrides"]["M5"] = {
        "waived_hard": ["M3"],
        "replaced_by_artifact": "primer:M3",
    }
    # Duplicate capstone ID inside tier rule + mismatched track_id alignment
    fellow = next(t for t in valid_manifest["certificate_tiers"] if t["id"] == "research_fellow")
    fellow["capstone_rule"] = "at_least_one_of:M4,M4"
    # Duplicate tier ID
    dup_tier = copy.deepcopy(
        next(t for t in valid_manifest["certificate_tiers"] if t["id"] == "foundations_micro")
    )
    dup_tier["track_id"] = "nonexistent_track"
    valid_manifest["certificate_tiers"].append(dup_tier)
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)

    rc, _, stderr = _invoke(validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only")

    assert rc == 1
    assert "optional_primers: 'M1' is already in tracks.track_a.modules" in stderr
    assert "'M0' is not a hard prereq of M4" in stderr
    assert "'M2' appears in both waived_hard and replaced_by_hard" in stderr
    assert "target 'M5' is not in tracks.track_a.modules" in stderr
    assert "duplicate module IDs in 'at_least_one_of:M4,M4'" in stderr
    assert "Duplicate certificate tier id 'foundations_micro'" in stderr
    assert "unknown track_id 'nonexistent_track'" in stderr


# ---------------------------------------------------------------------------
# Invariant 6: Draft 2020-12 JSON Schema violations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mutator", "expected_fragment"),
    [
        (lambda d: d.pop("notation"), "'notation' is a required property"),
        (lambda d: d.__setitem__("extra_key", True), "Additional properties are not allowed"),
        (lambda d: d.__setitem__("canonical_format", "json"), "'yaml' was expected"),
        (lambda d: d.__setitem__("schema_version", "v1.0"), "$.schema_version"),
        (
            lambda d: d["mastery_policy"].__setitem__("default_mcq_pass", 1.25),
            "$.mastery_policy.default_mcq_pass",
        ),
        (lambda d: d["modules"][1].__setitem__("id", "mod_1"), "$.modules[1].id"),
        (lambda d: d["modules"][1].__setitem__("tier", "advanced"), "$.modules[1].tier"),
        (lambda d: d["modules"][1]["hours"].__setitem__("min", 10.5), "$.modules[1].hours.min"),
        (
            lambda d: d["modules"][1]["prerequisites"].__setitem__("hard", ["M0", "M0"]),
            "has non-unique elements",
        ),
        (
            lambda d: d["tracks"]["track_a"]["prereq_overrides"].__setitem__(
                "M4", {"waived_hard": ["M2"]}
            ),
            "is not valid under any of the given schemas",
        ),
        (
            lambda d: d["tracks"]["track_a"].__setitem__("required_core", ["M0"]),
            "'capstone_choice' is a dependency of 'required_core'",
        ),
        (
            lambda d: d["certificate_tiers"][1].__setitem__("capstone_rule", "pass:M4"),
            "$.certificate_tiers[1].capstone_rule",
        ),
        (
            lambda d: d["tracks"]["track_a"].pop("estimated_hours"),
            "is not valid under any of the given schemas",
        ),
    ],
)
def test_i6_schema_violations(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
    mutator: Any,
    expected_fragment: str,
) -> None:
    mutator(valid_manifest)
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)

    rc, _, stderr = _invoke(validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only")

    assert rc == 1
    assert "FAIL [I6_SCHEMA]" in stderr
    assert expected_fragment in stderr


# ---------------------------------------------------------------------------
# StrictSafeLoader: Duplicate YAML keys & malformed input files (exit code 2)
# ---------------------------------------------------------------------------


def test_duplicate_top_level_yaml_key_rejected(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    yaml_text = yaml.safe_dump(valid_manifest, sort_keys=False) + "\nstatus: active\n"
    yaml_path = tmp_path / "dup_top.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")

    rc, _, stderr = _invoke(validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only")

    assert rc == 2
    assert "found duplicate key 'status'" in stderr


def test_duplicate_nested_yaml_key_rejected(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    yaml_text = yaml.safe_dump(valid_manifest, sort_keys=False)
    duplicate_block = (
        "tracks:\n"
        "  track_a:\n"
        "    title: Duplicate Track A\n"
        "    modules: [M0]\n"
        "    estimated_hours: {min: 2, max: 4}\n"
        "    prereq_overrides: {}\n"
    )
    assert "tracks:\n" in yaml_text
    yaml_text = yaml_text.replace("tracks:\n", duplicate_block, 1)
    yaml_path = tmp_path / "dup_nested.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")

    rc, _, stderr = _invoke(validator, capsys, yaml_path, tmp_path / "dag.json", "--check-only")

    assert rc == 2
    assert "found duplicate key 'track_a'" in stderr


def test_invalid_schema_and_malformed_yaml_return_exit_2(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("title: [unterminated\n", encoding="utf-8")
    rc_yaml, _, err_yaml = _invoke(
        validator, capsys, bad_yaml, tmp_path / "dag.json", "--check-only"
    )
    assert rc_yaml == 2
    assert "FATAL: Failed to load YAML" in err_yaml

    good_yaml = _write_yaml(tmp_path / "dag.yaml", valid_manifest)
    bad_schema = tmp_path / "bad.schema.json"
    bad_schema.write_text(json.dumps({"type": "not_a_json_type"}), encoding="utf-8")
    rc_schema, _, err_schema = _invoke(
        validator,
        capsys,
        good_yaml,
        tmp_path / "dag.json",
        "--check-only",
        schema_path=bad_schema,
    )
    assert rc_schema == 2
    assert "FATAL: Failed to load schema" in err_schema


# ---------------------------------------------------------------------------
# Compiled JSON sync drift, --sort-keys, and CRLF tolerance
# ---------------------------------------------------------------------------


def test_check_synced_missing_file_fails(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)
    missing_out = tmp_path / "dag.json"

    rc, _, stderr = _invoke(validator, capsys, yaml_path, missing_out, "--check-synced")

    assert rc == 1
    assert "FAIL [SYNC]" in stderr
    assert "does not exist" in stderr


def test_check_synced_passes_when_fresh_and_fails_on_drift(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)
    out_path = tmp_path / "dag.json"

    rc_build, _, err_build = _invoke(validator, capsys, yaml_path, out_path)
    assert rc_build == 0, err_build

    rc_ok, out_ok, err_ok = _invoke(
        validator, capsys, yaml_path, out_path, "--check-synced", "--strict"
    )
    assert rc_ok == 0, err_ok
    assert "verified synced" in out_ok

    # Mutate YAML title without recompiling dag.json -> drift detected.
    valid_manifest["title"] = "Updated Title Without Recompile"
    _write_yaml(yaml_path, valid_manifest)

    rc_drift, _, err_drift = _invoke(validator, capsys, yaml_path, out_path, "--check-synced")
    assert rc_drift == 1
    assert "FAIL [SYNC]" in err_drift
    assert "out of sync" in err_drift


def test_check_synced_tolerates_crlf_and_detects_sort_keys_mismatch(
    validator: Any,
    capsys: pytest.CaptureFixture[str],
    valid_manifest: dict[str, Any],
    tmp_path: Path,
) -> None:
    yaml_path = _write_yaml(tmp_path / "dag.yaml", valid_manifest)
    out_path = tmp_path / "dag.json"

    rc_build, _, err_build = _invoke(validator, capsys, yaml_path, out_path, "--strict")
    assert rc_build == 0, err_build

    crlf_text = out_path.read_text(encoding="utf-8").replace("\n", "\r\n")
    out_path.write_bytes(crlf_text.encode("utf-8"))

    rc_crlf, out_crlf, err_crlf = _invoke(
        validator, capsys, yaml_path, out_path, "--check-synced", "--strict"
    )
    assert rc_crlf == 0, err_crlf
    assert "verified synced" in out_crlf

    rc_unsorted, _, err_unsorted = _invoke(
        validator, capsys, yaml_path, out_path, "--check-synced", "--sort-keys"
    )
    assert rc_unsorted == 1
    assert "FAIL [SYNC]" in err_unsorted

    rc_sorted_build, _, err_sorted_build = _invoke(
        validator, capsys, yaml_path, out_path, "--sort-keys", "--strict"
    )
    assert rc_sorted_build == 0, err_sorted_build

    rc_sorted_ok, out_sorted_ok, err_sorted_ok = _invoke(
        validator, capsys, yaml_path, out_path, "--check-synced", "--sort-keys", "--strict"
    )
    assert rc_sorted_ok == 0, err_sorted_ok
    assert "verified synced" in out_sorted_ok