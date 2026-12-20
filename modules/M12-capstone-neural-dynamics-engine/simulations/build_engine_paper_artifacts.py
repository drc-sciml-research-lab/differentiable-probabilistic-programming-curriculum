# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "jax>=0.4.30",
#   "equinox>=0.11",
#   "diffrax>=0.6",
#   "optax>=0.2",
#   "numpy>=1.26",
#   "jsonschema>=4.18",
# ]
# ///
"""Standalone PEP 723 artifact builder for M12 Capstone A: Neural Dynamics Engine."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import jax
import jax.random as jr

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dpp_core.engine import (  # noqa: E402
    generate_reproducible_paper_figures,
    verify_sciml_and_fellow_certificates,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="M12 Capstone paper artifact & cert builder.")
    parser.add_argument("--no-plot", action="store_true")
    _ = parser.parse_args()

    res1 = generate_reproducible_paper_figures(jr.key(2026))
    res2 = generate_reproducible_paper_figures(jr.key(2026))
    assert res1["figures_sha256"] == res2["figures_sha256"]
    s = res1["suite"]
    print(
        "=== M12 Fractional & Heavy-Tailed Engine Suite ===\n"
        f"  M2 IFT abs_err={s['m2_ift_abs_err']:.3e}\n"
        f"  M4 Euler err={s['m4_euler_err']:.3e}  Kvaerno3 err={s['m4_kvaerno3_err']:.3e}\n"
        f"  M7 FFT err={s['m7_fft_direct_err']:.3e}  VJP beta err={s['m7_vjp_beta_err']:.3e}\n"
        f"  M7 L1 uniform={s['m7_order_uniform']:.3f}  graded={s['m7_order_graded']:.3f}\n"
        f"  M8 girsanov_blocked={s['m8_girsanov_blocked']}  ecf_grad_finite={s['m8_ecf_grad_finite']}\n"
        f"  all_passed={s['all_passed']}\n"
        f"  figures_sha256={res1['figures_sha256']}"
    )

    certs = verify_sciml_and_fellow_certificates(REPO_ROOT / "curriculum" / "dag.json")
    print("\n=== M12 Open Badges 3.0 Tier Verification ===")
    for tier_id, info in certs.items():
        print(
            f"  {tier_id}: eligible={info['eligible']}  sha256_match={info['sha256_match']}  "
            f"endorsements={info['earned_endorsements']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
