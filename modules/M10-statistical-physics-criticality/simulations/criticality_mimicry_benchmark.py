# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "jax>=0.4.30",
#   "numpy>=1.26",
#   "scipy>=1.11",
# ]
# ///
"""Standalone PEP 723 benchmark for M10 criticality, CSN falsification, and subsampling bias."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dpp_core.prng import make_key  # noqa: E402
from dpp_core.simulators.phantom_brain_wrapper import (  # noqa: E402
    PhantomBrainParams,
    csn_powerlaw_audit,
    estimate_branching_naive_and_mr,
    simulate_phantom_brain,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="M10 criticality & subsampling benchmark.")
    parser.add_argument("--no-plot", action="store_true")
    _ = parser.parse_args()

    sim = simulate_phantom_brain(
        make_key(42), 15000, PhantomBrainParams(sigma=0.95, beta=1.0, alpha=2.0, drive_rate=2.0, subsampling_frac=0.05)
    )
    full_m = estimate_branching_naive_and_mr(sim["true_activity"])
    sub_m = estimate_branching_naive_and_mr(sim["observed_activity"])
    print("=== M10 Subsampling Bias Reproduction (true sigma=0.95, p_obs=0.05) ===")
    print(f"  Full:       sigma_naive={full_m['sigma_naive']:.3f}  sigma_mr={full_m['sigma_mr']:.3f}")
    print(f"  Subsampled: sigma_naive={sub_m['sigma_naive']:.3f}  sigma_mr={sub_m['sigma_mr']:.3f}")

    rng = np.random.default_rng(7)
    exp_s = rng.exponential(scale=5.0, size=2000) + 1.0
    pl_s = (1.0 - rng.uniform(0, 1, size=2000)) ** (-1.0 / 0.6)
    c_exp = csn_powerlaw_audit(exp_s, x_min=1.0)
    c_pl = csn_powerlaw_audit(pl_s, x_min=1.0)
    print("\n=== M10 CSN Vuong LLR Audit ===")
    print(f"  Exponential sample: LLR_vs_exp={c_exp['llr_vs_exp']:+.1f} (p={c_exp['p_vs_exp']:.2e})")
    print(f"  Pareto (tau=1.6):   tau_hat={c_pl['tau_hat']:.3f}  LLR_vs_exp={c_pl['llr_vs_exp']:+.1f} (p={c_pl['p_vs_exp']:.2e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
