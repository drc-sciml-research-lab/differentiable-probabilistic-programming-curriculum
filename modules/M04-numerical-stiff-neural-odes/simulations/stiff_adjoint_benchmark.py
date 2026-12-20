# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "jax>=0.4.30",
#   "diffrax>=0.6",
#   "numpy>=1.26",
# ]
# ///
"""Standalone PEP 723 benchmark for M4 stiff stability, convergence order, and Diffrax adjoints."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dpp_core.stiff_odes import (  # noqa: E402
    compare_diffrax_adjoints,
    compare_explicit_vs_implicit_stiff,
    measure_solver_convergence_order,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="M4 stiff ODE & adjoint benchmark.")
    parser.add_argument("--no-plot", action="store_true")
    _ = parser.parse_args()

    st = compare_explicit_vs_implicit_stiff(stiffness=100.0, dt=0.05)
    print(f"=== M4 Prothero-Robinson (lam=100, dt=0.05) ===\n  Euler err={st['max_err_euler']:.3e}  Kvaerno3 err={st['max_err_kvaerno3']:.3e}")

    print("\n=== M4 Global Convergence Orders ===")
    for name in ("euler", "heun", "kvaerno3"):
        r = measure_solver_convergence_order(name)
        print(f"  {name:<10} slope={r['order']:.3f}")

    ad = compare_diffrax_adjoints(theta=1.2, stiffness=30.0)
    print(
        f"\n=== M4 Diffrax Adjoints (lam=30) ===\n  Recursive bias={ad['bias_recursive']:.3e}  "
        f"Backsolve bias={ad['bias_backsolve']:.3e}  Implicit bias={ad['bias_implicit']:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
