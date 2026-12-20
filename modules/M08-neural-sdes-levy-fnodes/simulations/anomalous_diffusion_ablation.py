# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "jax>=0.4.30",
#   "equinox>=0.11",
#   "diffrax>=0.6",
#   "optax>=0.2",
#   "numpy>=1.26",
# ]
# ///
"""Standalone PEP 723 benchmark for M8 Neural SDEs, Levy-SDEs, Caputo fNODEs, and ECF/FLOM."""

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

from dpp_core.neural_dynamics import (  # noqa: E402
    ecf_flom_loss,
    euler_maruyama_order_study,
    jump_girsanov_guard,
    run_anomalous_diffusion_ablation,
)
from dpp_core.processes import sample_alpha_stable  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="M8 Neural SDE / Levy-SDE / fNODE benchmark.")
    parser.add_argument("--no-plot", action="store_true")
    _ = parser.parse_args()

    k1, k2, k3 = jr.split(jr.key(2026), 3)
    ord_res = euler_maruyama_order_study(k1, n_paths=8192)
    print(
        "=== M8 Euler-Maruyama Coupled Antithetic GBM Orders ===\n"
        f"  strong order={ord_res['strong_order']:.3f} (theory 0.500)\n"
        f"  weak   order={ord_res['weak_order']:.3f} (theory 1.000)"
    )

    guard_ok = False
    try:
        jump_girsanov_guard(alpha=1.3, has_jumps=True)
    except ValueError:
        guard_ok = True
    k2a, k2b = jr.split(k2, 2)
    p_samp = sample_alpha_stable(k2a, (128,), alpha=1.3, scale=0.5)
    t_samp = sample_alpha_stable(k2b, (128,), alpha=1.3, scale=0.7)
    loss_val = float(ecf_flom_loss(p_samp, t_samp))
    grad_norm = float(jax.numpy.linalg.norm(jax.grad(lambda x: ecf_flom_loss(x, t_samp))(p_samp)))
    print(
        "\n=== M8 Girsanov Guard & ECF/FLOM Gradcheck (alpha=1.3) ===\n"
        f"  guard_blocked={guard_ok}  loss={loss_val:.4e}  ||grad||_2={grad_norm:.4e}"
    )

    abl = run_anomalous_diffusion_ablation(k3, n_samples=96, n_steps=30)
    print(
        "\n=== M8 Anomalous Diffusion Ablation (alpha_true=1.45) ===\n"
        f"  NeuralSDE   ECF/FLOM={abl['loss_neural_sde']:.4e}\n"
        f"  LevySDE     ECF/FLOM={abl['loss_levy_sde']:.4e}\n"
        f"  CaputoFNODE ECF/FLOM={abl['loss_caputo_fnode']:.4e}\n"
        f"  girsanov_blocked={abl['girsanov_blocked']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
