"""Interactive Marimo workbook for the Full Theory-to-Code Research Track (M0-M13 dual_capstone)."""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.random as jr
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    from dpp_core.prng import capture_runtime_metadata
    from dpp_core.research_track import (
        edge_m5_to_m6_m7,
        edge_m6_m10_to_m11,
        edge_m8_to_m10,
        run_dual_capstone_fellowship_audit,
    )

    dag_json = Path(__file__).resolve().parents[1] / "curriculum" / "dag.json"
    return (
        capture_runtime_metadata,
        dag_json,
        edge_m5_to_m6_m7,
        edge_m6_m10_to_m11,
        edge_m8_to_m10,
        jr,
        mo,
        np,
        plt,
        run_dual_capstone_fellowship_audit,
    )


@app.cell
def _(capture_runtime_metadata, mo):
    _meta = capture_runtime_metadata()
    mo.md(
        "\n\n".join(
            [
                "# Full Research Track — Unwaived Synthesis & Dual-Capstone Fellowship Lab",
                (
                    f"**Runtime:** JAX `{_meta['jax_version']}` · backend `{_meta['default_backend']}` · "
                    f"`x64={_meta['x64_enabled']}`  \n"
                    "**Track:** `full_research` (`M0`–`M13`, `prereq_overrides: {}`, `dual_capstone` endorsement)  \n"
                    "**Flow:** Step 0 Unwaived DAG & Gate Drawer → Step 1 Cross-Track Bridges → "
                    "Step 2 Dual-Capstone Audit, `fellowship_sha256` & Negative Results."
                ),
            ]
        )
    )
    return


@app.cell
def _(mo):
    mo.accordion(
        {
            "Step 0 — Unwaived full_research Dependency Map & Fellowship Gates (Click to expand)": mo.md(
                r"""
                Unlike `sciml_modeling` (waives `M5` & `M11`) or `regularity_diagnostics` (waives `M6` & `M8`),
                the **`full_research`** track enforces **`prereq_overrides: {}`** across all 14 modules (`M0`–`M13`):
                - `M5 → M6 / M7`: genuine LFSM increments fed into BlackJAX heavy-tail NUTS and GL FFT custom VJP.
                - `M8 → M10`: `LevyNeuralSDE` ($\alpha = 1.3$, $n = 4096$) increments audited for heavy-tail mimicry vs. genuine critical branching ($\sigma = 0.96$).
                - `M6 + M10 → M11`: tempered SMC combined with Equinox NPE, profile ridge collapse, and SBC calibration.

                **`research_fellow` extra requirements:** `blind_synthetic_recovery_audit` ($\ge 5/6$ with mimicry rejected)
                and non-empty `negative_result_and_limitation_statement`. Passing both `M12` and `M13` earns `dual_capstone`.
                """
            )
        }
    )
    return


@app.cell
def _(mo):
    step1_btn = mo.ui.run_button(label="Run Unwaived Cross-Track Bridges")
    mo.vstack([mo.md("### Step 1 — Exercise All Unwaived Cross-Track Edges (`M5→M6/M7`, `M8→M10`, `M6+M10→M11`)"), step1_btn])
    return (step1_btn,)


@app.cell
def _(edge_m5_to_m6_m7, edge_m6_m10_to_m11, edge_m8_to_m10, jr, mo, step1_btn):
    mo.stop(not step1_btn.value, mo.md("*Click **Run Unwaived Cross-Track Bridges**.*"))
    _k1, _k2, _k3 = jr.split(jr.key(2026), 3)
    _e1 = edge_m5_to_m6_m7(_k1)
    _e2 = edge_m8_to_m10(_k2)
    _e3 = edge_m6_m10_to_m11(_k3)
    _sbc_str = ", ".join(f"{k}={v:.3f}" for k, v in _e3["sbc_ks_pvalues"].items())

    mo.md(
        "\n\n".join(
            [
                "#### Unwaived Cross-Track Integration Results",
                (
                    "| Cross-Track Edge | Key Diagnostics | Passed |\n"
                    "| :--- | :--- | :---: |\n"
                    f"| `M5 → M6 / M7` | GL VJP finite=`{_e1['gl_vjp_finite']}`, NUTS leapfrog=`{_e1['nuts_leapfrog_ratio']:.2f}x`, tail exc=`{_e1['nuts_tail_excursion_ratio']:.2f}x` | `{_e1['edge_passed']}` |\n"
                    f"| `M8 → M10` | Levy=`{_e2['levy_label']}` ($h_{{shuf}}={_e2['levy_h_shuffled']:.3f}$), Branch=`{_e2['branch_label']}` ($\\sigma_{{MR}}={_e2['branch_sigma_mr']:.3f}$, $\\tau={_e2['branch_csn_tau_hat']:.3f}$) | `{_e2['edge_passed']}` |\n"
                    f"| `M6 + M10 → M11` | SMC mean=`{_e3['smc_mean']:.3f}`, ridge collapse=`{_e3['ridge_collapse_ratio']:.2f}x`, SBC KS $p$: `{_sbc_str}` | `{_e3['edge_passed']}` |"
                ),
            ]
        )
    )
    return


@app.cell
def _(mo):
    step2_btn = mo.ui.run_button(label="Run Dual-Capstone Fellowship Audit")
    mo.vstack([mo.md("### Step 2 — `M12 + M13` Dual-Capstone Audit, `fellowship_sha256` & Negative Results"), step2_btn])
    return (step2_btn,)


@app.cell
def _(dag_json, jr, mo, np, plt, run_dual_capstone_fellowship_audit, step2_btn):
    mo.stop(not step2_btn.value, mo.md("*Click **Run Dual-Capstone Fellowship Audit** (takes ~30–50 s on CPU).*"))
    _res = run_dual_capstone_fellowship_audit(jr.key(2026), dag_json)
    _m12 = _res["m12"]
    _e2 = _res["edges"]["m8_to_m10"]
    _cred = _res["credential"]
    _neg_rows = "\n".join(
        f"| `{it['id']}` | `{', '.join(it['modules'])}` | {it['title']} |"
        for it in _res["negative_results"]["items"]
    )

    _fig, _axes = plt.subplots(1, 2, figsize=(10.2, 3.5), constrained_layout=True)
    _axes[0].plot(_m12["relaxation_ts"], _m12["relaxation_us"], color="#2563eb", lw=2.0, label="M12 Caputo L1 (β=0.5)")
    _axes[0].plot(_m12["relaxation_ts"], np.exp(-_m12["relaxation_ts"]), "k--", lw=1.4, label="exp(-t) (β=1)")
    _axes[0].set_title("Capstone A (M12): Fractional Relaxation")
    _axes[0].set_xlabel("t")
    _axes[0].set_ylabel("u(t)")
    _axes[0].legend(fontsize=8)
    _axes[0].grid(alpha=0.3)

    _labels = ["M13 Blind\nAccuracy", "M8 Levy\nh_shuffled", "M10 Branch\nsigma_MR"]
    _vals = [float(_res["m13_blind"]["accuracy"]), float(_e2["levy_h_shuffled"]), float(_e2["branch_sigma_mr"])]
    _colors = ["#16a34a", "#f97316", "#2563eb"]
    _axes[1].bar(_labels, _vals, color=_colors, alpha=0.85)
    _axes[1].set_ylim(0.0, 1.15)
    _axes[1].set_title(f"Capstone B (M13) & M8→M10 Audit ({_res['m13_blind']['n_correct']}/{_res['m13_blind']['n_total']} blind)")
    _axes[1].set_ylabel("Metric value")
    _axes[1].grid(axis="y", alpha=0.3)
    _plot = mo.as_html(_fig)
    plt.close(_fig)

    _summary = mo.md(
        "\n\n".join(
            [
                "#### Dual-Capstone Manifest & OB 3.0 `research_fellow` Status",
                (
                    f"**`fellowship_sha256`:** `{_res['fellowship_sha256']}`  \n"
                    f"**`m12_figures_sha256`:** `{_res['canonical_manifest']['m12_figures_sha256']}`  \n"
                    f"**`m13_atlas_sha256`:** `{_res['canonical_manifest']['m13_atlas_sha256']}`  \n"
                    f"**`research_fellow`:** `eligible={_cred['eligible']}` · "
                    f"`endorsements={_cred['earned_endorsements']}` · "
                    f"`sha256_match={_cred['sha256_match']}` · "
                    f"`all_passed={_res['all_passed']}`"
                ),
                "#### Verified `negative_result_and_limitation_statement`",
                (
                    "| ID | Modules | Finding Summary |\n"
                    "| :--- | :--- | :--- |\n"
                    f"{_neg_rows}"
                ),
            ]
        )
    )
    mo.vstack([_plot, _summary])
    return


@app.cell
def _(mo):
    mo.md("""
    ### Step 3 — CLI Fellowship Verification

    ```bash
    JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen python scripts/run_full_research_audit.py --no-plot
    make ci test-all lint cert-dry-run-all
    ```
    """)
    return


if __name__ == "__main__":
    app.run()
