# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "jax>=0.4.30",
#   "equinox>=0.11",
#   "optax>=0.2",
#   "numpy>=1.26",
#   "scipy>=1.11",
# ]
# ///
"""Standalone PEP 723 benchmark for M11 profile-likelihood ridge collapse, NPE, and SBC."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dpp_core.inference.prewrapped_sbi_harness import (  # noqa: E402
    PARAM_NAMES,
    SbiHarnessConfig,
    compute_profile_likelihood_ridge,
    run_blind_holdout_audit,
    run_prewrapped_sbi,
    run_sbc_calibration,
    sample_coupled_prior,
    simulate_coupled_summary,
)
from dpp_core.prng import make_key  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="M11 identifiability & SBC audit.")
    parser.add_argument("--no-plot", action="store_true")
    _ = parser.parse_args()

    obs = simulate_coupled_summary(make_key(7), jnp.asarray([0.90, 0.78, 1.45]))
    gh = np.linspace(0.55, 0.88, 50)
    ga = np.linspace(1.25, 1.98, 50)
    r_no = compute_profile_likelihood_ridge(obs, grid_h=gh, grid_alpha=ga, use_shuffle_summary=False)
    r_yes = compute_profile_likelihood_ridge(obs, grid_h=gh, grid_alpha=ga, use_shuffle_summary=True)
    print("=== M11 Profile-Likelihood Ridge Area (ΔNLL <= 2) ===")
    print(f"  DFA only:          {r_no['ridge_area_frac']:.3f}")
    print(f"  Full+Shuffle/FLOM: {r_yes['ridge_area_frac']:.3f} (collapse {r_no['ridge_area_frac']/max(r_yes['ridge_area_frac'], 1e-4):.1f}x)")

    bundle = run_prewrapped_sbi(
        sample_coupled_prior,
        simulate_coupled_summary,
        obs,
        SbiHarnessConfig(num_simulations=2000, num_posterior_samples=500, seed=0, method="npe", num_epochs=250),
    )
    sbc = run_sbc_calibration(bundle, sample_coupled_prior, simulate_coupled_summary, n_sbc=120, n_posterior=99, seed=42)
    ho_th = sample_coupled_prior(make_key(900), 30)
    ho_obs = jax.vmap(simulate_coupled_summary)(jax.random.split(make_key(901), 30), ho_th)
    ho = run_blind_holdout_audit(bundle, ho_th, ho_obs, make_key(902))
    print("\n=== M11 SBC & Blind Holdout Audit ===")
    for j, name in enumerate(PARAM_NAMES):
        print(
            f"  {name:<6} KS_p={sbc['uniformity'][name]['ks_pvalue']:.3f}  "
            f"SBC_90={sbc['coverage_90'][j]:.2f}  HO_MAE={ho['mae'][j]:.3f}  HO_90={ho['coverage_90'][j]:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
