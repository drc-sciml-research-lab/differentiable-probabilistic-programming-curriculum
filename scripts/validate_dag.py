#!/usr/bin/env python3
"""Validate curriculum/dag.yaml against all 6 DAG invariants and compile dag.json.

Invariants enforced:
  1. Acyclicity (Kahn's algorithm) on global hard DAG, hard + recommended_prior
     DAG, and every track's effective overridden DAG.
  2. Depth exactness: depth(v) = 1 + max(depth(u)) for hard prereqs (0 if root);
     soft edges with depth(u) >= depth(v) must declare relation='corequisite'.
  3. Closed track subgraphs: every hard prereq of every module in a track either
     lies in track.modules or is explicitly waived & replaced in prereq_overrides;
     every replaced_by_hard target lies in track.modules.
  4. Hour rollups: min <= max on every hour range, and exact sum equality across
     tracks, certificate_tiers, and optional_endorsements (without double-counting).
  5. Cross-references: unique IDs/slugs/tier IDs, no self-loops or hard/soft
     collisions, bidirectional track <-> module membership, valid override targets,
     and tier-to-track alignment.
  6. Schema validation: Draft 2020-12 validation on both loaded YAML and the
     serialized JSON round-trip.
"""

from __future__ import annotations

import argparse
import heapq
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

CAPSTONE_RULE_RE = re.compile(
    r"^(?:"
    r"(?P<none>none)"
    r"|(?P<single_kind>must_pass):(?P<single_id>M(?:0|[1-9]\d*))"
    r"|(?P<multi_kind>at_least_one_of|all_of):(?P<multi_ids>M(?:0|[1-9]\d*)(?:,M(?:0|[1-9]\d*))*)"
    r")$"
)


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


@dataclass
class ValidationReport:
    """Collects errors and warnings across all validation invariants."""

    errors: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[tuple[str, str]] = field(default_factory=list)

    def error(self, invariant: str, message: str) -> None:
        self.errors.append((invariant, message))

    def warn(self, invariant: str, message: str) -> None:
        self.warnings.append((invariant, message))

    def ok(self, strict: bool = False) -> bool:
        return len(self.errors) == 0 and (not strict or len(self.warnings) == 0)


def _json_path(parts: list[Any] | tuple[Any, ...]) -> str:
    if not parts:
        return "$"
    out = "$"
    for part in parts:
        if isinstance(part, int):
            out += f"[{part}]"
        else:
            out += f".{part}"
    return out


def parse_capstone_rule(rule: str) -> tuple[str, list[str]]:
    """Parse a capstone or endorsement rule string into (kind, module_ids)."""
    match = CAPSTONE_RULE_RE.fullmatch(rule)
    if match is None:
        raise ValueError(f"Unparseable rule: {rule!r}")
    if match.group("none") is not None:
        return ("none", [])
    if match.group("single_kind") is not None:
        return (match.group("single_kind"), [match.group("single_id")])
    return (match.group("multi_kind"), match.group("multi_ids").split(","))


def _kahn_toposort(
    nodes: set[str],
    outgoing: dict[str, set[str]],
) -> tuple[list[str], list[str]]:
    """Deterministic Kahn's topological sort using a min-heap.

    Returns (ordered_nodes, trapped_nodes). If trapped_nodes is non-empty,
    the graph contains at least one directed cycle.
    """
    indegree: dict[str, int] = {n: 0 for n in nodes}
    for src in nodes:
        for dst in outgoing.get(src, set()):
            if dst in indegree:
                indegree[dst] += 1

    heap: list[str] = [n for n, deg in indegree.items() if deg == 0]
    heapq.heapify(heap)

    ordered: list[str] = []
    while heap:
        curr = heapq.heappop(heap)
        ordered.append(curr)
        for nxt in outgoing.get(curr, set()):
            if nxt in indegree:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    heapq.heappush(heap, nxt)

    trapped = sorted(n for n, deg in indegree.items() if deg > 0)
    return ordered, trapped


def _sum_hours(
    module_ids: set[str] | list[str],
    modules_by_id: dict[str, dict[str, Any]],
) -> tuple[int, int]:
    min_total = sum(modules_by_id[m]["hours"]["min"] for m in module_ids)
    max_total = sum(modules_by_id[m]["hours"]["max"] for m in module_ids)
    return (min_total, max_total)


def _check_hour_range_order(
    label: str,
    hr: dict[str, int],
    report: ValidationReport,
) -> None:
    if hr["min"] > hr["max"]:
        report.error(
            "I4_HOURS",
            f"{label}: hours.min ({hr['min']}) exceeds hours.max ({hr['max']})",
        )


def _expected_rule_hours(
    required_modules: list[str],
    rule: str,
    modules_by_id: dict[str, dict[str, Any]],
) -> tuple[int, int] | None:
    """Compute expected (min, max) hour range for a requirement + capstone rule."""
    kind, rule_ids = parse_capstone_rule(rule)
    req_set = set(required_modules)
    if not req_set.issubset(modules_by_id) or not set(rule_ids).issubset(modules_by_id):
        return None

    if kind == "none":
        return _sum_hours(req_set, modules_by_id)
    if kind in ("must_pass", "all_of"):
        return _sum_hours(req_set | set(rule_ids), modules_by_id)
    # at_least_one_of: add only capstone choices not already in required_modules
    base_min, base_max = _sum_hours(req_set, modules_by_id)
    extras = set(rule_ids) - req_set
    if not extras:
        return (base_min, base_max)
    extra_min = min(modules_by_id[m]["hours"]["min"] for m in extras)
    extra_max = max(modules_by_id[m]["hours"]["max"] for m in extras)
    return (base_min + extra_min, base_max + extra_max)


def check_schema(
    data: Any,
    schema: dict[str, Any],
    label: str,
    report: ValidationReport,
) -> bool:
    """Invariant 6: Validate data against Draft 2020-12 JSON Schema."""
    validator = Draft202012Validator(schema)
    errors = sorted(
        validator.iter_errors(data),
        key=lambda e: [str(p) for p in e.absolute_path],
    )
    for err in errors:
        report.error("I6_SCHEMA", f"[{label}] {_json_path(list(err.absolute_path))}: {err.message}")
    return len(errors) == 0


def check_cross_references(
    data: dict[str, Any],
    report: ValidationReport,
) -> dict[str, dict[str, Any]]:
    """Invariant 5: ID uniqueness, referential integrity, and bidirectional links."""
    modules_by_id: dict[str, dict[str, Any]] = {}
    seen_slugs: dict[str, str] = {}
    tracks: dict[str, dict[str, Any]] = data["tracks"]

    # Module ID and slug uniqueness
    for idx, mod in enumerate(data["modules"]):
        mid = mod["id"]
        slug = mod["slug"]
        if mid in modules_by_id:
            report.error("I5_XREF", f"Duplicate module id '{mid}' at modules[{idx}]")
            continue
        modules_by_id[mid] = mod

        if slug in seen_slugs:
            report.error(
                "I5_XREF",
                f"Duplicate module slug '{slug}' shared by '{seen_slugs[slug]}' and '{mid}'",
            )
        else:
            seen_slugs[slug] = mid

    # Module prerequisites and track references
    for mid, mod in modules_by_id.items():
        hard = mod["prerequisites"]["hard"]
        soft = mod["prerequisites"]["soft"]
        hard_set = set(hard)

        for dep in hard:
            if dep == mid:
                report.error("I5_XREF", f"{mid}: self-loop in prerequisites.hard")
            elif dep not in modules_by_id:
                report.error("I5_XREF", f"{mid}: unknown hard prerequisite '{dep}'")

        seen_soft: set[str] = set()
        for entry in soft:
            sdep = entry["id"]
            if sdep == mid:
                report.error("I5_XREF", f"{mid}: self-loop in prerequisites.soft")
            elif sdep not in modules_by_id:
                report.error("I5_XREF", f"{mid}: unknown soft prerequisite '{sdep}'")
            if sdep in seen_soft:
                report.error("I5_XREF", f"{mid}: duplicate soft prerequisite '{sdep}'")
            seen_soft.add(sdep)
            if sdep in hard_set:
                report.error(
                    "I5_XREF",
                    f"{mid}: '{sdep}' appears in both hard and soft prerequisites",
                )

        for tid in mod["tracks"]:
            if tid not in tracks:
                report.error("I5_XREF", f"{mid}: references unknown track '{tid}'")
            elif mid not in tracks[tid]["modules"]:
                report.error(
                    "I5_XREF",
                    f"{mid}: lists track '{tid}', but '{mid}' is missing from tracks.{tid}.modules",
                )

    # Track membership, optional fields, and prereq_overrides
    for tid, track in tracks.items():
        t_mods = set(track["modules"])
        for mid in track["modules"]:
            if mid not in modules_by_id:
                report.error("I5_XREF", f"tracks.{tid}.modules: unknown module '{mid}'")
            elif tid not in modules_by_id[mid]["tracks"]:
                report.error(
                    "I5_XREF",
                    f"tracks.{tid}.modules includes '{mid}', but '{tid}' is missing from {mid}.tracks",
                )

        if "required_core" in track and "capstone_choice" in track:
            core = set(track["required_core"])
            caps = set(track["capstone_choice"])
            for mid in core | caps:
                if mid not in modules_by_id:
                    report.error("I5_XREF", f"tracks.{tid}: unknown core/capstone module '{mid}'")
            overlap = sorted(core & caps)
            if overlap:
                report.error(
                    "I5_XREF",
                    f"tracks.{tid}: required_core and capstone_choice overlap: {overlap}",
                )
            if core | caps != t_mods:
                report.error(
                    "I5_XREF",
                    f"tracks.{tid}: required_core | capstone_choice must equal tracks.{tid}.modules",
                )

        for primer in track.get("optional_primers", []):
            if primer not in modules_by_id:
                report.error(
                    "I5_XREF",
                    f"tracks.{tid}.optional_primers: unknown module '{primer}'",
                )
            elif primer in t_mods:
                report.error(
                    "I5_XREF",
                    f"tracks.{tid}.optional_primers: '{primer}' is already in tracks.{tid}.modules",
                )

        for target_mid, ov in track["prereq_overrides"].items():
            if target_mid not in modules_by_id:
                report.error(
                    "I5_XREF",
                    f"tracks.{tid}.prereq_overrides: unknown target module '{target_mid}'",
                )
                continue
            if target_mid not in t_mods:
                report.error(
                    "I5_XREF",
                    f"tracks.{tid}.prereq_overrides: target '{target_mid}' is not in tracks.{tid}.modules",
                )
            actual_hard = set(modules_by_id[target_mid]["prerequisites"]["hard"])
            waived = set(ov["waived_hard"])
            for w in sorted(waived):
                if w not in modules_by_id:
                    report.error(
                        "I5_XREF",
                        f"tracks.{tid}.prereq_overrides.{target_mid}.waived_hard: unknown module '{w}'",
                    )
                elif w not in actual_hard:
                    report.error(
                        "I5_XREF",
                        f"tracks.{tid}.prereq_overrides.{target_mid}.waived_hard: '{w}' is not a hard prereq of {target_mid}",
                    )
            for rep in ov.get("replaced_by_hard", []):
                if rep == target_mid:
                    report.error(
                        "I5_XREF",
                        f"tracks.{tid}.prereq_overrides.{target_mid}.replaced_by_hard: self-loop on '{rep}'",
                    )
                if rep not in modules_by_id:
                    report.error(
                        "I5_XREF",
                        f"tracks.{tid}.prereq_overrides.{target_mid}.replaced_by_hard: unknown module '{rep}'",
                    )
                if rep in waived:
                    report.error(
                        "I5_XREF",
                        f"tracks.{tid}.prereq_overrides.{target_mid}: '{rep}' appears in both waived_hard and replaced_by_hard",
                    )

    # Certificate tiers and endorsements
    seen_tier_ids: set[str] = set()
    for tier in data["certificate_tiers"]:
        tier_id = tier["id"]
        if tier_id in seen_tier_ids:
            report.error("I5_XREF", f"Duplicate certificate tier id '{tier_id}'")
        seen_tier_ids.add(tier_id)

        req_set = set(tier["required_modules"])
        for mid in req_set:
            if mid not in modules_by_id:
                report.error(
                    "I5_XREF",
                    f"certificate_tiers.{tier_id}.required_modules: unknown module '{mid}'",
                )

        kind, rule_ids = parse_capstone_rule(tier["capstone_rule"])
        if len(rule_ids) != len(set(rule_ids)):
            report.error(
                "I5_XREF",
                f"certificate_tiers.{tier_id}.capstone_rule: duplicate module IDs in '{tier['capstone_rule']}'",
            )
        for rid in rule_ids:
            if rid not in modules_by_id:
                report.error(
                    "I5_XREF",
                    f"certificate_tiers.{tier_id}.capstone_rule: unknown module '{rid}'",
                )

        track_id = tier.get("track_id")
        if track_id is not None:
            if track_id not in tracks:
                report.error(
                    "I5_XREF",
                    f"certificate_tiers.{tier_id}: unknown track_id '{track_id}'",
                )
            else:
                tr = tracks[track_id]
                tr_mods = set(tr["modules"])
                if kind == "none" and req_set != tr_mods:
                    report.error(
                        "I5_XREF",
                        f"certificate_tiers.{tier_id}: required_modules does not match tracks.{track_id}.modules",
                    )
                elif kind in ("must_pass", "all_of") and (req_set | set(rule_ids)) != tr_mods:
                    report.error(
                        "I5_XREF",
                        f"certificate_tiers.{tier_id}: required_modules | capstone_rule must equal tracks.{track_id}.modules",
                    )
                elif kind == "at_least_one_of":
                    if "required_core" in tr and "capstone_choice" in tr:
                        if req_set != set(tr["required_core"]) or set(rule_ids) != set(tr["capstone_choice"]):
                            report.error(
                                "I5_XREF",
                                f"certificate_tiers.{tier_id}: must align with tracks.{track_id} required_core/capstone_choice",
                            )
                    elif not req_set.issubset(tr_mods) or (req_set | set(rule_ids)) != tr_mods:
                        report.error(
                            "I5_XREF",
                            f"certificate_tiers.{tier_id}: required_modules | capstone_rule must equal tracks.{track_id}.modules",
                        )

        seen_endorsements: set[str] = set()
        for end in tier.get("optional_endorsements", []):
            eid = end["id"]
            if eid in seen_endorsements:
                report.error(
                    "I5_XREF",
                    f"certificate_tiers.{tier_id}: duplicate endorsement id '{eid}'",
                )
            seen_endorsements.add(eid)
            _, erule_ids = parse_capstone_rule(end["rule"])
            if len(erule_ids) != len(set(erule_ids)):
                report.error(
                    "I5_XREF",
                    f"certificate_tiers.{tier_id}.optional_endorsements.{eid}: duplicate IDs in '{end['rule']}'",
                )
            for rid in erule_ids:
                if rid not in modules_by_id:
                    report.error(
                        "I5_XREF",
                        f"certificate_tiers.{tier_id}.optional_endorsements.{eid}: unknown module '{rid}'",
                    )

    return modules_by_id


def check_acyclicity(
    data: dict[str, Any],
    modules_by_id: dict[str, dict[str, Any]],
    report: ValidationReport,
) -> list[str] | None:
    """Invariant 1: Acyclicity on hard, hard+recommended_prior, and track graphs."""
    all_nodes = set(modules_by_id.keys())

    # 1a. Global hard DAG
    hard_out: dict[str, set[str]] = {n: set() for n in all_nodes}
    for mid, mod in modules_by_id.items():
        for dep in mod["prerequisites"]["hard"]:
            if dep in all_nodes:
                hard_out[dep].add(mid)

    hard_order, hard_trapped = _kahn_toposort(all_nodes, hard_out)
    if hard_trapped:
        report.error(
            "I1_ACYCLIC",
            f"Cycle detected in global hard prerequisite graph (nodes in/blocked by cycle: {hard_trapped})",
        )
        hard_order_result: list[str] | None = None
    else:
        hard_order_result = hard_order

    # 1b. Global hard + recommended_prior soft edges
    ext_out: dict[str, set[str]] = {n: set(adj) for n, adj in hard_out.items()}
    for mid, mod in modules_by_id.items():
        for sdep in mod["prerequisites"]["soft"]:
            if sdep["relation"] == "recommended_prior" and sdep["id"] in all_nodes:
                ext_out[sdep["id"]].add(mid)

    _, ext_trapped = _kahn_toposort(all_nodes, ext_out)
    if ext_trapped:
        report.error(
            "I1_ACYCLIC",
            f"Cycle detected in global hard + recommended_prior graph (nodes in/blocked by cycle: {ext_trapped})",
        )

    # 1c. Per-track effective overridden DAGs
    for tid, track in data["tracks"].items():
        t_nodes = set(track["modules"]) & all_nodes
        overrides = track["prereq_overrides"]
        t_out: dict[str, set[str]] = {n: set() for n in t_nodes}
        for mid in t_nodes:
            ov = overrides.get(mid, {})
            waived = set(ov.get("waived_hard", []))
            replaced = set(ov.get("replaced_by_hard", []))
            eff_deps = (set(modules_by_id[mid]["prerequisites"]["hard"]) - waived) | replaced
            for dep in eff_deps:
                if dep in t_nodes:
                    t_out[dep].add(mid)

        _, t_trapped = _kahn_toposort(t_nodes, t_out)
        if t_trapped:
            report.error(
                "I1_ACYCLIC",
                f"Cycle detected in effective track graph '{tid}' (nodes in/blocked by cycle: {t_trapped})",
            )

    return hard_order_result


def check_depth_exactness(
    modules_by_id: dict[str, dict[str, Any]],
    topo_order: list[str] | None,
    report: ValidationReport,
) -> None:
    """Invariant 2: Hard-edge depth exactness and soft-edge relation discipline."""
    if topo_order is None:
        report.error(
            "I2_DEPTH",
            "Skipped exact depth computation because global hard graph is cyclic",
        )
        return

    computed_depth: dict[str, int] = {}
    for mid in topo_order:
        valid_hard = [
            u for u in modules_by_id[mid]["prerequisites"]["hard"] if u in computed_depth
        ]
        expected = 0 if not valid_hard else 1 + max(computed_depth[u] for u in valid_hard)
        computed_depth[mid] = expected
        declared = modules_by_id[mid]["depth"]
        if declared != expected:
            report.error(
                "I2_DEPTH",
                f"{mid}: declared depth {declared} != expected {expected} (hard prereqs: {valid_hard})",
            )

    for mid, mod in modules_by_id.items():
        dst_depth = computed_depth[mid]
        for sdep in mod["prerequisites"]["soft"]:
            src = sdep["id"]
            if src not in computed_depth:
                continue
            src_depth = computed_depth[src]
            rel = sdep["relation"]
            if src_depth >= dst_depth and rel != "corequisite":
                report.error(
                    "I2_DEPTH",
                    f"Soft edge {src}(depth={src_depth}) -> {mid}(depth={dst_depth}) must declare relation='corequisite' (got '{rel}')",
                )
            elif src_depth < dst_depth and rel == "corequisite":
                report.warn(
                    "I2_DEPTH",
                    f"Soft edge {src}(depth={src_depth}) -> {mid}(depth={dst_depth}) has relation='corequisite' despite src_depth < dst_depth",
                )


def check_closed_track_subgraphs(
    data: dict[str, Any],
    modules_by_id: dict[str, dict[str, Any]],
    report: ValidationReport,
) -> None:
    """Invariant 3: Track hard prerequisites are closed or explicitly overridden."""
    for tid, track in data["tracks"].items():
        t_mods = set(track["modules"])
        overrides = track["prereq_overrides"]

        for mid in track["modules"]:
            if mid not in modules_by_id:
                continue
            ov = overrides.get(mid, {})
            waived = set(ov.get("waived_hard", []))
            replaced_hard = set(ov.get("replaced_by_hard", []))
            hard = set(modules_by_id[mid]["prerequisites"]["hard"])

            missing = sorted((hard - t_mods) - waived)
            if missing:
                report.error(
                    "I3_CLOSED_TRACK",
                    f"tracks.{tid}.{mid}: hard prerequisites {missing} lie outside track without prereq_overrides",
                )

            outside_replacements = sorted(replaced_hard - t_mods)
            if outside_replacements:
                report.error(
                    "I3_CLOSED_TRACK",
                    f"tracks.{tid}.{mid}: replaced_by_hard targets {outside_replacements} lie outside track",
                )


def check_hour_rollups(
    data: dict[str, Any],
    modules_by_id: dict[str, dict[str, Any]],
    report: ValidationReport,
) -> None:
    """Invariant 4: min <= max bounds and exact rollup sums for tracks and tiers."""
    for mid, mod in modules_by_id.items():
        _check_hour_range_order(f"modules.{mid}", mod["hours"], report)

    for tid, track in data["tracks"].items():
        t_mods = track["modules"]
        if not set(t_mods).issubset(modules_by_id):
            continue

        if "estimated_hours" in track:
            eh = track["estimated_hours"]
            _check_hour_range_order(f"tracks.{tid}.estimated_hours", eh, report)
            exp = _sum_hours(t_mods, modules_by_id)
            if (eh["min"], eh["max"]) != exp:
                report.error(
                    "I4_HOURS",
                    f"tracks.{tid}.estimated_hours: declared ({eh['min']}, {eh['max']}) != sum {exp}",
                )

        if "estimated_hours_single_capstone" in track:
            eh = track["estimated_hours_single_capstone"]
            _check_hour_range_order(f"tracks.{tid}.estimated_hours_single_capstone", eh, report)
            core = track.get("required_core", [])
            caps = track.get("capstone_choice", [])
            if core and caps and (set(core) | set(caps)).issubset(modules_by_id):
                core_min, core_max = _sum_hours(core, modules_by_id)
                cap_min = min(modules_by_id[c]["hours"]["min"] for c in caps)
                cap_max = max(modules_by_id[c]["hours"]["max"] for c in caps)
                exp = (core_min + cap_min, core_max + cap_max)
                if (eh["min"], eh["max"]) != exp:
                    report.error(
                        "I4_HOURS",
                        f"tracks.{tid}.estimated_hours_single_capstone: declared ({eh['min']}, {eh['max']}) != expected {exp}",
                    )

        if "estimated_hours_both_capstones" in track:
            eh = track["estimated_hours_both_capstones"]
            _check_hour_range_order(f"tracks.{tid}.estimated_hours_both_capstones", eh, report)
            core = track.get("required_core", [])
            caps = track.get("capstone_choice", [])
            if len(caps) != 2:
                report.error(
                    "I4_HOURS",
                    f"tracks.{tid}.estimated_hours_both_capstones requires exactly 2 capstone_choice entries (got {len(caps)})",
                )
            elif (set(core) | set(caps)).issubset(modules_by_id):
                exp = _sum_hours(set(core) | set(caps), modules_by_id)
                if (eh["min"], eh["max"]) != exp:
                    report.error(
                        "I4_HOURS",
                        f"tracks.{tid}.estimated_hours_both_capstones: declared ({eh['min']}, {eh['max']}) != expected {exp}",
                    )

    for tier in data["certificate_tiers"]:
        tier_id = tier["id"]
        eh = tier["estimated_hours"]
        _check_hour_range_order(f"certificate_tiers.{tier_id}.estimated_hours", eh, report)
        exp = _expected_rule_hours(tier["required_modules"], tier["capstone_rule"], modules_by_id)
        if exp is not None and (eh["min"], eh["max"]) != exp:
            report.error(
                "I4_HOURS",
                f"certificate_tiers.{tier_id}.estimated_hours: declared ({eh['min']}, {eh['max']}) != expected {exp}",
            )

        for end in tier.get("optional_endorsements", []):
            eid = end["id"]
            teh = end["total_estimated_hours"]
            _check_hour_range_order(
                f"certificate_tiers.{tier_id}.optional_endorsements.{eid}.total_estimated_hours",
                teh,
                report,
            )
            eexp = _expected_rule_hours(tier["required_modules"], end["rule"], modules_by_id)
            if eexp is not None and (teh["min"], teh["max"]) != eexp:
                report.error(
                    "I4_HOURS",
                    f"certificate_tiers.{tier_id}.optional_endorsements.{eid}.total_estimated_hours: "
                    f"declared ({teh['min']}, {teh['max']}) != expected {eexp}",
                )


def load_yaml(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    return yaml.load(text, Loader=StrictSafeLoader)


def load_schema(path: Path) -> dict[str, Any]:
    schema = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(schema, dict):
        raise ValueError(f"Schema at {path} must be a JSON object")
    Draft202012Validator.check_schema(schema)
    return schema


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate curriculum/dag.yaml invariants and compile curriculum/dag.json."
    )
    parser.add_argument(
        "--yaml",
        type=Path,
        default=Path("curriculum/dag.yaml"),
        help="Path to canonical YAML DAG manifest (default: curriculum/dag.yaml)",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=Path("curriculum/schemas/dag.schema.json"),
        help="Path to Draft 2020-12 JSON Schema (default: curriculum/schemas/dag.schema.json)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("curriculum/dag.json"),
        help="Path for compiled JSON output (default: curriculum/dag.json)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-only",
        action="store_true",
        help="Validate invariants without writing curriculum/dag.json",
    )
    mode.add_argument(
        "--check-synced",
        action="store_true",
        help="Validate invariants and fail if --out differs from the compiled JSON",
    )
    parser.add_argument(
        "--sort-keys",
        action="store_true",
        help="Sort JSON object keys lexicographically on output (default preserves YAML order)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat warnings as validation failures",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    try:
        schema = load_schema(args.schema)
    except (OSError, json.JSONDecodeError, SchemaError, ValueError) as exc:
        print(f"FATAL: Failed to load schema '{args.schema}': {exc}", file=sys.stderr)
        return 2

    try:
        data = load_yaml(args.yaml)
    except (OSError, yaml.YAMLError) as exc:
        print(f"FATAL: Failed to load YAML '{args.yaml}': {exc}", file=sys.stderr)
        return 2

    report = ValidationReport()

    # Invariant 6 (YAML payload) must pass before structural graph checks.
    if not check_schema(data, schema, str(args.yaml), report):
        _print_report(report)
        return 1

    # Invariant 5 -> 1 -> 2 -> 3 -> 4
    modules_by_id = check_cross_references(data, report)
    topo_order = check_acyclicity(data, modules_by_id, report)
    check_depth_exactness(modules_by_id, topo_order, report)
    check_closed_track_subgraphs(data, modules_by_id, report)
    check_hour_rollups(data, modules_by_id, report)

    # Compile and verify emitted JSON round-trip against Invariant 6.
    compiled_text = json.dumps(
        data,
        indent=2,
        ensure_ascii=False,
        sort_keys=args.sort_keys,
    ) + "\n"
    roundtripped = json.loads(compiled_text)
    check_schema(roundtripped, schema, f"compiled:{args.out}", report)

    if not report.ok(strict=args.strict):
        _print_report(report)
        return 1

    if args.check_synced:
        if not args.out.exists():
            print(f"FAIL [SYNC]: '{args.out}' does not exist; run without --check-synced to compile.", file=sys.stderr)
            return 1
        existing_text = args.out.read_text(encoding="utf-8").replace("\r\n", "\n")
        if existing_text != compiled_text:
            print(
                f"FAIL [SYNC]: '{args.out}' is out of sync with '{args.yaml}'. "
                f"Re-run: python scripts/validate_dag.py",
                file=sys.stderr,
            )
            return 1
        action = f"verified synced with {args.out}"
    elif args.check_only:
        action = "check-only (no file written)"
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(compiled_text)
        action = f"compiled -> {args.out}"

    _print_report(report)
    print(
        f"PASS: 6/6 invariants valid "
        f"({len(modules_by_id)} modules, {len(data['tracks'])} tracks, "
        f"{len(data['certificate_tiers'])} tiers) — {action}."
    )
    return 0


def _print_report(report: ValidationReport) -> None:
    for inv, msg in report.warnings:
        print(f"WARN [{inv}]: {msg}", file=sys.stderr)
    for inv, msg in report.errors:
        print(f"FAIL [{inv}]: {msg}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())