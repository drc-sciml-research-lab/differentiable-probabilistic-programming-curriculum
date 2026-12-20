#!/usr/bin/env python3
"""Offline CLI verifier and dry-run issuer for Open Badges 3.0 local certificates."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from jsonschema import Draft202012Validator

from dpp_cert.gate_evaluator import evaluate_tier, load_dag_json, parse_rule
from dpp_cert.interfaces import LearnerProfile, ModuleCompletion
from dpp_cert.local_hash_signer import LocalSha256ManifestSigner, compute_credential_sha256
from dpp_cert.open_badge_builder import build_open_badge_credential
from dpp_cert.pdf_renderer import ReportLabCertificateRenderer

DEFAULT_SCHEMA = Path("curriculum/schemas/open_badge_v3.schema.json")
DEFAULT_DAG = Path("curriculum/dag.json")


def verify_bundle(
    cert_dir: Path,
    *,
    schema_path: Path = DEFAULT_SCHEMA,
    dag_path: Path | None = DEFAULT_DAG,
) -> list[str]:
    """Verify credential.json, manifest.json, dag.json hash, and optional credential.pdf."""
    errors: list[str] = []
    cred_path = cert_dir / "credential.json"
    manifest_path = cert_dir / "manifest.json"
    pdf_path = cert_dir / "credential.pdf"

    if not cred_path.exists():
        return [f"Missing {cred_path}"]
    if not manifest_path.exists():
        return [f"Missing {manifest_path}"]

    credential = json.loads(cred_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    validator = Draft202012Validator(schema)
    for err in sorted(validator.iter_errors(credential), key=lambda e: list(e.absolute_path)):
        errors.append(f"SCHEMA: {err.message}")

    actual_sha = compute_credential_sha256(credential)
    expected_sha = manifest.get("credential_sha256")
    if actual_sha != expected_sha:
        errors.append(f"HASH_MISMATCH: computed {actual_sha} != manifest {expected_sha}")

    if credential.get("id") != manifest.get("credential_id"):
        errors.append("ID_MISMATCH: credential.id != manifest.credential_id")

    if dag_path is not None and dag_path.exists():
        _, dag_sha = load_dag_json(dag_path)
        if manifest.get("dag_sha256") != dag_sha:
            errors.append(f"DAG_HASH_MISMATCH: current {dag_sha} != manifest {manifest.get('dag_sha256')}")

    if pdf_path.exists():
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(pdf_path))
            meta = reader.metadata or {}
            subject = str(meta.get("/Subject", ""))
            if str(credential.get("id", "")) not in subject or actual_sha not in subject:
                errors.append(f"PDF_META_MISMATCH: /Subject does not match credential ID and SHA-256 ({subject!r})")
        except ImportError:
            pass

    return errors


def dry_run_issue(
    out_dir: Path,
    *,
    dag_path: Path = DEFAULT_DAG,
    schema_path: Path = DEFAULT_SCHEMA,
    tier_id: str = "foundations_micro",
) -> int:
    """Issue a synthetic certificate bundle and immediately verify it offline."""
    dag_data, dag_sha = load_dag_json(dag_path)
    tier = next(t for t in dag_data["certificate_tiers"] if t["id"] == tier_id)
    _, cap_ids = parse_rule(tier["capstone_rule"])
    needed_ids = list(dict.fromkeys([*tier["required_modules"], *cap_ids]))
    completions = {
        mid: ModuleCompletion(
            module_id=mid,
            mcq_score=0.95,
            rubric_score=0.90,
            tests_passed=True,
            artifact_sha256="0" * 64,
        )
        for mid in needed_ids
    }
    extras = set(tier.get("extra_requirements", []))
    evaluation = evaluate_tier(dag_data, tier_id, completions, extra_requirements_met=extras)
    learner = LearnerProfile(learner_id="dry-run-001", display_name="Dry-Run Verification Learner")
    cred = build_open_badge_credential(
        learner,
        evaluation,
        completions,
        dag_sha256=dag_sha,
        curriculum_id=dag_data["curriculum_id"],
    )
    artifact = LocalSha256ManifestSigner().sign(cred, dag_sha256=dag_sha)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "credential.json").write_text(json.dumps(artifact.credential, indent=2) + "\n", encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps(artifact.manifest, indent=2) + "\n", encoding="utf-8")
    pdf_path = ReportLabCertificateRenderer().render(artifact, out_dir / "credential.pdf")

    errors = verify_bundle(out_dir, schema_path=schema_path, dag_path=dag_path)
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1

    print(
        f"PASS: dry-run issued & verified {tier_id} ({artifact.credential_id}) "
        f"sha256={artifact.credential_sha256[:16]}... pdf={pdf_path.name} ({pdf_path.stat().st_size} bytes)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify or dry-run issue local OB 3.0 certificates.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", type=Path, help="Directory containing credential.json & manifest.json.")
    mode.add_argument("--dry-run-issue", action="store_true", help="Issue and verify a synthetic credential.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for --dry-run-issue.")
    parser.add_argument("--dag", type=Path, default=DEFAULT_DAG, help="Path to compiled curriculum/dag.json.")
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA, help="Path to OB 3.0 JSON Schema.")
    parser.add_argument("--tier", default="foundations_micro", help="Tier ID for --dry-run-issue.")
    args = parser.parse_args(argv)

    if args.dry_run_issue:
        if args.out_dir is not None:
            return dry_run_issue(args.out_dir, dag_path=args.dag, schema_path=args.schema, tier_id=args.tier)
        with tempfile.TemporaryDirectory() as td:
            return dry_run_issue(Path(td), dag_path=args.dag, schema_path=args.schema, tier_id=args.tier)

    errors = verify_bundle(args.verify, schema_path=args.schema, dag_path=args.dag)
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1
    print(f"PASS: certificate bundle verified at {args.verify}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
