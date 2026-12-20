# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "jax>=0.4.30",
#   "equinox>=0.11",
#   "optax>=0.2",
#   "numpy>=1.26",
#   "scipy>=1.11",
#   "jsonschema>=4.18",
# ]
# ///
"""Standalone PEP 723 runner building the M13 Dependency Atlas, blind audit, and cert check."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dpp_core.atlas import (  # noqa: E402
    build_dependency_atlas,
    run_blind_synthetic_recovery_audit,
    verify_diagnostics_track_certificate,
)
from dpp_core.prng import make_key  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Build M13 Dependency Atlas monograph artifacts.")
    parser.add_argument("--no-plot", action="store_true")
    _ = parser.parse_args()

    atlas = build_dependency_atlas(make_key(2026))
    print(f"=== M13 Dependency Atlas ===\n  atlas_sha256 = {atlas['atlas_sha256']}")
    for k, v in atlas["perturbations"].items():
        print(f"  {k}: dfa={v['dfa']:.3f}  db3={v['db3_wav']:.3f}  flom={v['besov_flom']:.3f}")

    audit = run_blind_synthetic_recovery_audit(make_key(314))
    print(f"\n=== M13 Blind Synthetic Recovery Audit: {audit['n_correct']}/{audit['n_total']} ===")
    for r in audit["records"]:
        print(f"  {r['case_id']:<24} true={r['true_regime']:<28} pred={r['predicted_regime']:<28} ok={r['matched']}")

    cert = verify_diagnostics_track_certificate(REPO_ROOT / "curriculum" / "dag.json")
    print(f"\n=== M13 OB 3.0 Cert Dry-Run ===\n  tier={cert['tier_id']}  sha256_match={cert['sha256_match']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
