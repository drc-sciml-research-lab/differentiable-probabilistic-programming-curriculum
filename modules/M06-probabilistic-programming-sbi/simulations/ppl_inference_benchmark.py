# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "jax>=0.4.30",
#   "numpyro>=0.15",
#   "blackjax>=1.2",
#   "equinox>=0.11",
#   "optax>=0.2",
#   "numpy>=1.26",
# ]
# ///
"""Standalone PEP 723 benchmark for M6 NUTS ergodicity, ELBO variance, tempered SMC, and SBC."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dpp_core.inference.ppl_benchmarks import (  # noqa: E402
    compare_pathwise_vs_score_elbo_grad,
    diagnose_hmc_heavy_tail_ergodicity,
    run_hierarchical_sbc_benchmark,
    run_tempered_smc_1d,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="M6 PPL & SBC inference benchmark.")
    parser.add_argument("--no-plot", action="store_true")
    _ = parser.parse_args()

    k1, k2, k3, k4 = jr.split(jr.key(2026), 4)
    erg = diagnose_hmc_heavy_tail_ergodicity(k1, n_samples=500, n_warmup=250)
    print(
        "=== M6 BlackJAX NUTS Heavy-Tail Ergodicity ===\n"
        f"  Gaussian: acf1={erg['gaussian']['acf1']:.3f}  max|x|={erg['gaussian']['max_abs']:.2f}  "
        f"mean_steps={erg['gaussian']['mean_leapfrog_steps']:.2f}  eps={erg['gaussian']['step_size']:.3f}\n"
        f"  Cauchy:   acf1={erg['cauchy']['acf1']:.3f}  max|x|={erg['cauchy']['max_abs']:.2f}  "
        f"mean_steps={erg['cauchy']['mean_leapfrog_steps']:.2f}  eps={erg['cauchy']['step_size']:.3f}\n"
        f"  Ratios:   leapfrog={erg['leapfrog_ratio']:.2f}x  tail_excursion={erg['tail_excursion_ratio']:.2f}x"
    )

    elbo = compare_pathwise_vs_score_elbo_grad(k2, mu=0.5, log_sigma=-0.2, n_mc=512, n_trials=20)
    print(
        "\n=== M6 ELBO Gradient Estimators & NumPyro SVI ===\n"
        f"  exact={elbo['exact_grad_mu']:.4f}  pathwise={elbo['mean_pathwise_grad']:.4f} (var={elbo['var_pathwise']:.3e})  "
        f"reinforce={elbo['mean_score_grad']:.4f} (var={elbo['var_score']:.3e})  "
        f"VRF={elbo['variance_reduction_factor']:.1f}x\n"
        f"  SVI fit:  mu={elbo['svi_mu']:.3f}  sigma={elbo['svi_sigma']:.3f}"
    )

    y_obs = jnp.asarray(1.5, dtype=jnp.float64)
    smc = run_tempered_smc_1d(
        k3,
        lambda th: -0.5 * ((y_obs - th) / 0.5) ** 2,
        lambda k, n: jr.normal(k, (n,), dtype=jnp.float64),
        n_particles=400,
        n_temps=8,
    )
    print(f"\n=== M6 Tempered SMC (y=1.5, exact N(1.2, 0.447)) ===\n  mean={smc['mean']:.3f}  std={smc['std']:.3f}")

    sbc = run_hierarchical_sbc_benchmark(k4, n_sbc=120, n_posterior=99)
    print(
        "\n=== M6 SBC Calibration Audit ===\n"
        f"  Exact Conjugate: ks_p={sbc['exact_ks_pvalue']:.3f}  cov90={sbc['exact_coverage_90']:.3f}\n"
        f"  Equinox NPE:     ks_p={sbc['npe_ks_pvalue']:.3f}  cov90={sbc['npe_coverage_90']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
