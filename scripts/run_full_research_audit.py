# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "jax>=0.4.30",
#   "equinox>=0.11",
#   "diffrax>=0.6",
#   "numpyro>=0.15",
#   "blackjax>=1.2",
#   "optax>=0.2",
#   "numpy>=1.26",
#   "scipy>=1.11",
#   "jsonschema>=4.18",
#   "reportlab>=4.0",
# ]
# ///
"""Standalone PEP 723 runner for the unwaived full_research track and dual-capstone audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jax
import jax.random as jr

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dpp_cert.gate_evaluator import evaluate_tier, load_dag_json  # noqa: E402
from dpp_cert.interfaces import LearnerProfile, ModuleCompletion  # noqa: E402
from dpp_cert.local_hash_signer import LocalSha256ManifestSigner  # noqa: E402
from dpp_cert.open_badge_builder import build_open_badge_credential  # noqa: E402
from dpp_cert.pdf_renderer import ReportLabCertificateRenderer  # noqa: E402
from dpp_core.research_track import run_dual_capstone_fellowship_audit  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run unwaived full_research dual-capstone audit.")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--out-cert-dir", type=Path, default=None, help="Optional directory to emit OB 3.0 bundle.")
    args = parser.parse_args()

    dag_path = REPO_ROOT / "curriculum" / "dag.json"
    res = run_dual_capstone_fellowship_audit(jr.key(2026), dag_path)
    e1 = res["edges"]["m5_to_m6_m7"]
    e2 = res["edges"]["m8_to_m10"]
    e3 = res["edges"]["m6_m10_to_m11"]
    cred = res["credential"]

    print("=== Full Research Track Unwaived Integration ===")
    print(
        f"  M5->M6/M7:    passed={e1['edge_passed']}  vjp_finite={e1['gl_vjp_finite']}  "
        f"nuts_leapfrog={e1['nuts_leapfrog_ratio']:.2f}x  tail_exc={e1['nuts_tail_excursion_ratio']:.2f}x"
    )
    print(
        f"  M8->M10:      passed={e2['edge_passed']}  levy={e2['levy_label']} (h_shuf={e2['levy_h_shuffled']:.3f}, d={e2['levy_d_hat']:+.3f})  "
        f"branch={e2['branch_label']} (sigma_mr={e2['branch_sigma_mr']:.3f}, n_aval={e2['branch_n_avalanches']}, tau={e2['branch_csn_tau_hat']:.3f}, llr={e2['branch_csn_llr']:.1f})"
    )
    print(
        f"  M6+M10->M11:  passed={e3['edge_passed']}  smc_mean={e3['smc_mean']:.3f}  smc_std={e3['smc_std']:.3f}  "
        f"ridge_collapse={e3['ridge_collapse_ratio']:.2f}x  sbc_p={ {k: round(v, 3) for k, v in e3['sbc_ks_pvalues'].items()} }"
    )
    print("\n=== Dual Capstone & Research Fellow Audit ===")
    print(f"  m12_figures_sha256={res['canonical_manifest']['m12_figures_sha256']}")
    print(f"  m13_atlas_sha256={res['canonical_manifest']['m13_atlas_sha256']}")
    print(f"  blind_audit={res['m13_blind']['n_correct']}/{res['m13_blind']['n_total']}  mimicry_rejected={res['m13_blind']['mimicry_rejected']}")
    print(f"  negative_results={len(res['negative_results']['items'])}")
    print(f"  fellowship_sha256={res['fellowship_sha256']}")
    print(
        f"  research_fellow: eligible={cred['eligible']}  endorsements={cred['earned_endorsements']}  "
        f"sha256_match={cred['sha256_match']}"
    )
    print(f"  all_passed={res['all_passed']}")

    if args.out_cert_dir is not None:
        dag_data, dag_sha = load_dag_json(dag_path)
        completions = {
            m["id"]: ModuleCompletion(
                module_id=m["id"],
                mcq_score=0.95,
                rubric_score=0.91,
                tests_passed=True,
                artifact_sha256=res["fellowship_sha256"],
            )
            for m in dag_data["modules"]
        }
        ev = evaluate_tier(
            dag_data,
            "research_fellow",
            completions,
            extra_requirements_met=set(cred["extra_requirements_met"]),
        )
        learner = LearnerProfile(learner_id="research-fellow-dual", display_name="Full Research Track Candidate")
        ob_cred = build_open_badge_credential(learner, ev, completions, dag_sha256=dag_sha, curriculum_id=dag_data["curriculum_id"])
        artifact = LocalSha256ManifestSigner().sign(ob_cred, dag_sha256=dag_sha)
        args.out_cert_dir.mkdir(parents=True, exist_ok=True)
        (args.out_cert_dir / "credential.json").write_text(json.dumps(artifact.credential, indent=2) + "\n", encoding="utf-8")
        (args.out_cert_dir / "manifest.json").write_text(json.dumps(artifact.manifest, indent=2) + "\n", encoding="utf-8")
        pdf = ReportLabCertificateRenderer().render(artifact, args.out_cert_dir / "credential.pdf")
        print(f"  wrote OB 3.0 bundle -> {args.out_cert_dir} ({pdf.name}, {pdf.stat().st_size} bytes)")

    return 0 if res["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
