# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "jax>=0.4.30",
#     "numpy>=1.26",
#     "matplotlib>=3.9",
# ]
# ///
"""Standalone reproducible sweep comparing empirical MF-DFA h(q) against theory.

Usage:
    uv run --frozen python modules/M09-lrd-heavy-tails-variance-trap/simulations/crossover_sweep.py --no-plot
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from dpp_core.estimators import (
    estimate_besov_flom_hurst,
    estimate_hurst_mfdfa,
    estimate_hurst_wavelet_logabs,
    theoretical_mfdfa_hq,
)
from dpp_core.prng import capture_runtime_metadata, make_key, split_keys
from dpp_core.processes import sample_alpha_stable, sample_lfsn_fft

jax.config.update("jax_enable_x64", True)


def run_case(
    name: str,
    *,
    seed: int,
    n: int,
    n_rep: int,
    alpha: float,
    hurst: float,
    qs: np.ndarray,
    scales: tuple[int, ...],
) -> dict[str, np.ndarray]:
    keys = split_keys(make_key(seed), n_rep)
    qs_jax = jnp.asarray(qs, dtype=jnp.float64)
    is_iid = abs(hurst - 1.0 / alpha) < 1e-10

    def _gen(k: jax.Array) -> jax.Array:
        if is_iid:
            return sample_alpha_stable(k, (n,), alpha=alpha, beta=0.0, scale=1.0)
        return sample_lfsn_fft(k, n, hurst=hurst, alpha=alpha, mesh=4, trunc=256)

    xs = jax.vmap(_gen)(keys)
    h_mfdfa = jax.vmap(lambda x: estimate_hurst_mfdfa(x, scales=scales, qs=qs_jax))(xs)
    h_wav = jax.vmap(lambda x: estimate_hurst_wavelet_logabs(x, min_level=2, max_level=7))(xs)
    h_flom = jax.vmap(lambda x: estimate_besov_flom_hurst(x, p=0.6, min_level=2, max_level=7))(xs)
    jax.block_until_ready((h_mfdfa, h_wav, h_flom))

    h_emp_med = np.median(np.asarray(h_mfdfa), axis=0)
    h_theo = np.asarray(theoretical_mfdfa_hq(qs_jax, hurst, alpha))
    return {
        "name": np.array([name]),
        "qs": qs,
        "h_emp_med": h_emp_med,
        "h_theo": h_theo,
        "wav_med": np.array([float(np.median(np.asarray(h_wav)))]),
        "flom_med": np.array([float(np.median(np.asarray(h_flom)))]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M9 MF-DFA heavy-tail crossover sweep.")
    parser.add_argument("--no-plot", action="store_true", help="Skip saving matplotlib figure.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("mfdfa_crossover.png"),
        help="Output figure path when plotting is enabled.",
    )
    parser.add_argument("--n", type=int, default=4096, help="Series length.")
    parser.add_argument("--rep", type=int, default=24, help="Monte Carlo replicates.")
    args = parser.parse_args(argv)

    qs = np.array([0.4, 0.8, 1.2, 1.6, 2.0, 3.0, 4.0], dtype=np.float64)
    scales = (16, 32, 64, 128, 256, 512)
    cases = [
        ("i.i.d. alpha=1.3 (d=0, H=0.769)", 101, 1.3, 1.0 / 1.3),
        ("LFSM alpha=1.4, H=0.80 (d=+0.086)", 202, 1.4, 0.80),
    ]

    meta = capture_runtime_metadata()
    print(
        f"Runtime: JAX {meta['jax_version']} | backend={meta['default_backend']} | x64={meta['x64_enabled']}"
    )
    results = []
    for name, seed, alpha, hurst in cases:
        res = run_case(
            name, seed=seed, n=args.n, n_rep=args.rep, alpha=alpha, hurst=hurst, qs=qs, scales=scales
        )
        results.append(res)
        print(f"\n=== {name} ===")
        print(
            f"  db3 log-abs median H_hat = {res['wav_med'][0]:.3f} | "
            f"Besov/FLOM (p=0.6) median = {res['flom_med'][0]:.3f} | true H = {hurst:.3f}"
        )
        print(f"  {'q':>5s} | {'h_emp(med)':>10s} | {'h_theo':>8s} | {'err':>8s}")
        for q, he, ht in zip(qs, res["h_emp_med"], res["h_theo"], strict=True):
            print(f"  {q:5.2f} | {he:10.3f} | {ht:8.3f} | {he - ht:+8.3f}")

    print("\nHow to read the LFSM crossover:")
    print("  1. For q <= alpha, E[|X|^q] < inf and MF-DFA stays flat near true H.")
    print("  2. For q > alpha, extreme jumps (M_N ~ N^(1/alpha)) bend h(q) onto d + 1/q — spurious multifractality.")
    print("  3. At q = 2 (classical DFA), i.i.d. alpha=1.3 collapses to h(2) ~ 0.50 (hiding H=0.769); LFSM drops to d + 0.50.")
    print("  4. Always separate memory d = H - 1/alpha from tail scaling 1/alpha via db3 log-abs / FLOM + shuffling.")

    if not args.no_plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True)
        for ax, res in zip(axes, results, strict=True):
            ax.plot(res["qs"], res["h_theo"], "k--", lw=2.0, label="Theory h(q)")
            ax.plot(res["qs"], res["h_emp_med"], "o-", lw=1.8, label="Empirical MF-DFA (median)")
            ax.axvline(2.0, color="crimson", ls=":", label="Classical DFA (q=2)")
            ax.set_title(str(res["name"][0]))
            ax.set_xlabel("Moment order q")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        axes[0].set_ylabel("Generalized Hurst exponent h(q)")
        fig.text(
            0.5,
            0.01,
            "Flat plateau for q <= alpha recovers H; downward bend for q > alpha follows h(q) = d + 1/q (single-jump dominance, not true multifractality).",
            ha="center",
            fontsize=8.5,
            color="#334155",
        )
        fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
        fig.savefig(args.out, dpi=150)
        print(f"\nSaved figure -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
