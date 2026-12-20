"""Evaluate certificate-tier eligibility against compiled curriculum/dag.json."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from dpp_cert.interfaces import GateEvaluationResult, ModuleCompletion

_RULE_RE = re.compile(
    r"^(?:"
    r"(?P<none>none)"
    r"|(?P<single_kind>must_pass):(?P<single_id>M(?:0|[1-9]\d*))"
    r"|(?P<multi_kind>at_least_one_of|all_of):(?P<multi_ids>M(?:0|[1-9]\d*)(?:,M(?:0|[1-9]\d*))*)"
    r")$"
)


def load_dag_json(dag_path: Path) -> tuple[dict[str, Any], str]:
    """Load compiled ``curriculum/dag.json`` and return ``(data, sha256_hex)``."""
    raw = dag_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    return json.loads(raw.decode("utf-8")), digest


def parse_rule(rule: str) -> tuple[str, list[str]]:
    """Parse a DAG capstone or endorsement rule string."""
    match = _RULE_RE.fullmatch(rule)
    if match is None:
        raise ValueError(f"Unparseable rule: {rule!r}")
    if match.group("none") is not None:
        return ("none", [])
    if match.group("single_kind") is not None:
        return (match.group("single_kind"), [match.group("single_id")])
    return (match.group("multi_kind"), match.group("multi_ids").split(","))


def _module_passed(
    mod: dict[str, Any],
    rec: ModuleCompletion | None,
    mastery_policy: dict[str, Any],
) -> tuple[bool, str | None]:
    if rec is None:
        return False, "not submitted"
    gate = mod["mastery_gate"]
    mcq_min = gate.get("mcq_min_score")
    if mcq_min is not None:
        if rec.mcq_score is None or rec.mcq_score < mcq_min:
            return False, f"MCQ score {rec.mcq_score} < required {mcq_min}"

    rubric_min = gate.get("rubric_min_score")
    if rubric_min is None:
        rubric_min = gate.get("short_answer_rubric_min")
    if rubric_min is not None:
        if rec.rubric_score is None or rec.rubric_score < rubric_min:
            return False, f"rubric score {rec.rubric_score} < required {rubric_min}"

    if gate.get("automated_tests") or gate.get("coding_checks"):
        if not rec.tests_passed:
            return False, "automated tests/checks not passed"

    _ = mastery_policy  # reserved for default fallback checks
    return True, None


def _rule_satisfied(rule: str, passed_set: set[str]) -> tuple[bool, list[str]]:
    kind, ids = parse_rule(rule)
    if kind == "none":
        return True, []
    if kind in ("must_pass", "all_of"):
        missing = [mid for mid in ids if mid not in passed_set]
        return len(missing) == 0, missing
    # at_least_one_of
    if any(mid in passed_set for mid in ids):
        return True, []
    return False, list(ids)


def evaluate_tier(
    dag_data: dict[str, Any],
    tier_id: str,
    completions: dict[str, ModuleCompletion],
    extra_requirements_met: set[str] | None = None,
) -> GateEvaluationResult:
    """Evaluate whether ``completions`` satisfy certificate tier ``tier_id``."""
    tiers = {t["id"]: t for t in dag_data["certificate_tiers"]}
    if tier_id not in tiers:
        raise KeyError(f"Unknown certificate tier {tier_id!r}. Available: {sorted(tiers)}")

    tier = tiers[tier_id]
    modules_by_id = {m["id"]: m for m in dag_data["modules"]}
    policy = dag_data.get("mastery_policy", {})
    extras_met = extra_requirements_met or set()

    passed_all: set[str] = set()
    reasons: list[str] = []
    for mid, mod in modules_by_id.items():
        ok, why = _module_passed(mod, completions.get(mid), policy)
        if ok:
            passed_all.add(mid)
        elif mid in tier["required_modules"]:
            reasons.append(f"{mid}: {why}")

    missing_required = tuple(m for m in tier["required_modules"] if m not in passed_all)
    cap_ok, missing_caps = _rule_satisfied(tier["capstone_rule"], passed_all)
    if not cap_ok:
        reasons.append(f"capstone_rule '{tier['capstone_rule']}' unsatisfied (needs {missing_caps})")

    missing_extras = tuple(
        req for req in tier.get("extra_requirements", []) if req not in extras_met
    )
    if missing_extras:
        reasons.append(f"missing extra requirements: {list(missing_extras)}")

    earned_endorsements: list[str] = []
    for end in tier.get("optional_endorsements", []):
        end_ok, _ = _rule_satisfied(end["rule"], passed_all)
        if end_ok:
            earned_endorsements.append(end["id"])

    eligible = (not missing_required) and cap_ok and (not missing_extras)
    return GateEvaluationResult(
        tier_id=tier_id,
        tier_title=tier["title"],
        eligible=eligible,
        passed_modules=tuple(sorted(passed_all)),
        missing_modules=missing_required,
        missing_capstone_options=tuple(missing_caps),
        earned_endorsements=tuple(earned_endorsements),
        missing_extra_requirements=missing_extras,
        reasons=tuple(reasons),
    )
