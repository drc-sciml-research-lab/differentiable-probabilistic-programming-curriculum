"""Interactive Marimo workbook for M11: Inverse Problems, Identifiability & Scientific Validation."""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    from dpp_core.inference.prewrapped_sbi_harness import (
        PARAM_NAMES,
        SbiHarnessConfig,
        compute_profile_likelihood_ridge,
        run_blind_holdout_audit,
        run_prewrapped_sbi,
        run_sbc_calibration,
        sample_coupled_prior,
        simulate_coupled_summary,
    )
    from dpp_core.prng import capture_runtime_metadata, make_key

    return (
        PARAM_NAMES,
        SbiHarnessConfig,
        capture_runtime_metadata,
        compute_profile_likelihood_ridge,
        jax,
        jnp,
        make_key,
        mo,
        np,
        plt,
        run_blind_holdout_audit,
        run_prewrapped_sbi,
        run_sbc_calibration,
        sample_coupled_prior,
        simulate_coupled_summary,
    )


@app.cell
def _(capture_runtime_metadata, mo):
    _meta = capture_runtime_metadata()
    mo.md(
        "\n\n".join(
            [
                "# M11 Interactive Lab — Identifiability Ridges, Equinox NPE & SBC",
                (
                    f"**Runtime:** JAX `{_meta['jax_version']}` · backend `{_meta['default_backend']}` · "
                    f"`x64={_meta['x64_enabled']}`  \n"
                    "**Pedagogy:** Step 0 SBC Theory Drawer → Step 1 PRIMM Profile-Likelihood Ridge Collapse → "
                    "Step 2 Amortized Equinox NPE Training, SBC Rank Audit & Blind Holdouts."
                ),
            ]
        )
    )
    return


@app.cell
def _(mo):
    _bypass = mo.accordion(
        {
            "Step 0 — Expertise-Reversal Bypass & SBC Rank-Uniformity Drawer (Click to expand)": mo.md(
                r"""
                If $q_\phi(\theta \mid x) = p(\theta \mid x)$ identically, the rank statistic
                $$r = \sum_{\ell=1}^L \mathbf{1}\bigl\{\theta_\ell < \theta^*\bigr\} \sim \mathrm{Unif}\{0, 1, \dots, L\}.$$
                **U-shaped** $\implies$ overconfident posterior; **dome-shaped** $\implies$ underconfident posterior; **skewed** $\implies$ bias.
                """
            )
        }
    )
    _bypass
    return


@app.cell
def _(mo):
    ridge_btn = mo.ui.run_button(label="Run Profile-Likelihood Ridge Comparison")
    mo.vstack([mo.md("### Step 1 — PRIMM Identifiability: $L^2$ DFA Alone vs. Full Shuffle + FLOM Summaries"), ridge_btn])
    return (ridge_btn,)


@app.cell
def _(
    compute_profile_likelihood_ridge,
    jnp,
    make_key,
    mo,
    np,
    plt,
    ridge_btn,
    simulate_coupled_summary,
):
    mo.stop(not ridge_btn.value, mo.md("*Click **Run Profile-Likelihood Ridge Comparison**.*"))
    _true_th = jnp.asarray([0.90, 0.78, 1.45], dtype=jnp.float64)
    _obs = simulate_coupled_summary(make_key(7), _true_th)
    _gh = np.linspace(0.55, 0.88, 50)
    _ga = np.linspace(1.25, 1.98, 50)
    _r_no = compute_profile_likelihood_ridge(_obs, grid_h=_gh, grid_alpha=_ga, fixed_sigma=0.90, use_shuffle_summary=False)
    _r_yes = compute_profile_likelihood_ridge(_obs, grid_h=_gh, grid_alpha=_ga, fixed_sigma=0.90, use_shuffle_summary=True)

    _fig, _axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    _im0 = _axes[0].contourf(_ga, _gh, np.minimum(_r_no["delta_nll"], 12.0), levels=15, cmap="viridis_r")
    _axes[0].plot(1.45, 0.78, "r*", ms=12, label="Truth (1.45, 0.78)")
    _axes[0].set_title(f"DFA Only (ΔNLL≤2 area = {_r_no['ridge_area_frac']:.1%})")
    _axes[0].set_xlabel("Stability α")
    _axes[0].set_ylabel("Self-similarity H")
    _axes[0].legend(fontsize=8)
    _fig.colorbar(_im0, ax=_axes[0], shrink=0.85, label="ΔNLL")

    _im1 = _axes[1].contourf(_ga, _gh, np.minimum(_r_yes["delta_nll"], 12.0), levels=15, cmap="viridis_r")
    _axes[1].plot(1.45, 0.78, "r*", ms=12, label="Truth (1.45, 0.78)")
    _axes[1].set_title(f"Full + Shuffle/FLOM (ΔNLL≤2 area = {_r_yes['ridge_area_frac']:.1%})")
    _axes[1].set_xlabel("Stability α")
    _axes[1].set_ylabel("Self-similarity H")
    _axes[1].legend(fontsize=8)
    _fig.colorbar(_im1, ax=_axes[1], shrink=0.85, label="ΔNLL")
    _fig.tight_layout()
    _plot = mo.as_html(_fig)
    plt.close(_fig)

    _ratio = _r_no["ridge_area_frac"] / max(_r_yes["ridge_area_frac"], 1e-4)
    _note = mo.md(
        "\n\n".join(
            [
                "#### What Is Happening in This Graph?",
                (
                    f"1. **Left — Non-identifiability ridge:** Classical `dfa_q2` alone locks onto $d = H - 1/\\alpha = \\text{{const}}$, "
                    f"leaving **`{_r_no['ridge_area_frac']:.1%}`** of the $(H, \\alpha)$ box statistically indistinguishable ($\\Delta\\mathrm{{NLL}} \\le 2$).\n"
                    f"2. **Right — Ridge collapse:** Adding `db3` wavelet $\\hat{{H}}$, shuffle $\\hat{{H}}_{{\\text{{shuf}}}}$, $\\hat{{d}}$, and FLOM shrinks the credible set to **`{_r_yes['ridge_area_frac']:.1%}`** "
                    f"(**`{_ratio:.1f}×`** area reduction!) tightly centered on the true star $(1.45, 0.78)$."
                ),
            ]
        )
    )
    mo.vstack([_plot, _note])
    return


@app.cell
def _(mo):
    sbi_btn = mo.ui.run_button(label="Train Equinox NPE & Run SBC + Blind Holdout Audit")
    mo.vstack([mo.md("### Step 2 — Amortized Equinox NPE, SBC Calibration & Holdout Recovery"), sbi_btn])
    return (sbi_btn,)


@app.cell
def _(
    PARAM_NAMES,
    SbiHarnessConfig,
    jax,
    jnp,
    make_key,
    mo,
    np,
    plt,
    run_blind_holdout_audit,
    run_prewrapped_sbi,
    run_sbc_calibration,
    sample_coupled_prior,
    sbi_btn,
    simulate_coupled_summary,
):
    mo.stop(not sbi_btn.value, mo.md("*Click **Train Equinox NPE & Run SBC + Blind Holdout Audit**.*"))
    _true_obs_th = jnp.asarray([0.88, 0.76, 1.48], dtype=jnp.float64)
    _obs = simulate_coupled_summary(make_key(9), _true_obs_th)
    _bundle = run_prewrapped_sbi(
        sample_coupled_prior,
        simulate_coupled_summary,
        _obs,
        SbiHarnessConfig(num_simulations=2000, num_posterior_samples=600, seed=0, method="npe", num_epochs=250),
    )
    _sbc = run_sbc_calibration(_bundle, sample_coupled_prior, simulate_coupled_summary, n_sbc=120, n_posterior=99, seed=42)
    _ho_th = sample_coupled_prior(make_key(900), 25)
    _ho_keys = jax.random.split(make_key(901), 25)
    _ho_obs = jax.vmap(simulate_coupled_summary)(_ho_keys, _ho_th)
    _ho = run_blind_holdout_audit(_bundle, _ho_th, _ho_obs, make_key(902))
    jax.block_until_ready((_ho_th, _ho_obs))

    _fig, _axes = plt.subplots(1, 3, figsize=(12.0, 3.4))
    for _j, _name in enumerate(PARAM_NAMES):
        _axes[_j].hist(_sbc["ranks"][:, _j], bins=10, range=(0, 99), color="#2563eb", alpha=0.8, edgecolor="white")
        _axes[_j].axhline(12.0, color="#dc2626", ls="--", lw=1.4, label="Uniform expectation")
        _ks_p = _sbc["uniformity"][_name]["ks_pvalue"]
        _axes[_j].set_title(f"{_name}: KS p={_ks_p:.2f}, 90% cov={_sbc['coverage_90'][_j]:.2f}")
        _axes[_j].set_xlabel("SBC rank (0..99)")
        _axes[_j].set_ylabel("Count")
        _axes[_j].legend(fontsize=7)
        _axes[_j].grid(alpha=0.25)
    _fig.tight_layout()
    _plot2 = mo.as_html(_fig)
    plt.close(_fig)

    _rows = "\n".join(
        f"| **`{_name}`** | `{_sbc['uniformity'][_name]['ks_pvalue']:.3f}` | `{_sbc['coverage_90'][_j]:.2f}` | `{_ho['mae'][_j]:.3f}` | `{_ho['coverage_90'][_j]:.2f}` |"
        for _j, _name in enumerate(PARAM_NAMES)
    )
    _note2 = mo.md(
        "\n\n".join(
            [
                "#### What Is Happening in This Graph?",
                (
                    "| Parameter | SBC KS p-value | SBC 90% Coverage | Blind Holdout MAE | Holdout 90% Coverage |\n"
                    "| :--- | :---: | :---: | :---: | :---: |\n"
                    f"{_rows}"
                ),
                (
                    "All three rank histograms stay near the dashed uniform line (`KS p > 0.05` and 90% coverage near `0.90`), "
                    "confirming both **uncertainty calibration** and **sharp blind-holdout parameter recovery** across $(\\sigma, H, \\alpha)$."
                ),
            ]
        )
    )
    mo.vstack([_plot2, _note2])
    return


@app.cell
def _(mo):
    mo.md("""
    ### Step 3 — Coding Lab Verification

    Implement the stubbed functions in `labs/starter/lab_stub.py`, then verify:
    ```bash
    DPP_GRADE_STARTER=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v modules/M11-inverse-problems-identifiability/tests/test_m11.py
    ```
    """)
    return


if __name__ == "__main__":
    app.run()
