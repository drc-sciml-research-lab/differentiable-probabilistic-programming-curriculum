"""Interactive Marimo capstone workbook for M13: Dependency Atlas & Criticality Regime Monograph."""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import jax

    jax.config.update("jax_enable_x64", True)
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    from dpp_core.atlas import (
        build_dependency_atlas,
        run_blind_synthetic_recovery_audit,
        verify_diagnostics_track_certificate,
    )
    from dpp_core.prng import capture_runtime_metadata, make_key

    dag_json = Path(__file__).resolve().parents[3] / "curriculum" / "dag.json"
    return (
        build_dependency_atlas,
        capture_runtime_metadata,
        dag_json,
        jax,
        make_key,
        mo,
        np,
        plt,
        run_blind_synthetic_recovery_audit,
        verify_diagnostics_track_certificate,
    )


@app.cell
def _(capture_runtime_metadata, mo):
    _meta = capture_runtime_metadata()
    mo.md(
        "\n\n".join(
            [
                "# M13 Capstone — Dependency Atlas & Criticality Regime Monograph",
                (
                    f"**Runtime:** JAX `{_meta['jax_version']}` · backend `{_meta['default_backend']}` · "
                    f"`x64={_meta['x64_enabled']}`  \n"
                    "**Track:** `regularity_diagnostics` (`M0, M1, M3, M5, M9, M10, M11, M13` · 174–212 h · `applied_practitioner_diagnostics`)."
                ),
            ]
        )
    )
    return


@app.cell
def _(mo):
    _brief = mo.accordion(
        {
            "Step 0 — Capstone Defense Checklist & Required Monograph Sections (Click to expand)": mo.md(
                """
                Required rubric threshold: **`0.85`** with **`self_audit`** + **`independent_or_panel_rubric_review`**.

                1. **`moment_and_regularity_regime_map`** — Deterministic `(H, α)` bias atlas (`atlas_sha256`) + trend/outlier perturbations.
                2. **`identifiability_and_mimicry_audit`** — 6-regime label-free blind synthetic recovery & mimicry rejection.
                3. **`limitations_and_negative_results`** — Honest breakdown regimes, truncation limits, and misspecification boundaries.
                """
            )
        }
    )
    _brief
    return


@app.cell
def _(mo):
    atlas_btn = mo.ui.run_button(label="Build Reproducible Dependency Atlas")
    mo.vstack([mo.md("### Step 1 — Moment & Regularity Regime Atlas (`jax.vmap` + Equinox Neural Fusion)"), atlas_btn])
    return (atlas_btn,)


@app.cell
def _(atlas_btn, build_dependency_atlas, jax, make_key, mo, plt):
    mo.stop(not atlas_btn.value, mo.md("*Click **Build Reproducible Dependency Atlas**.*"))
    _atlas = build_dependency_atlas(make_key(2026), h_grid=(0.55, 0.70, 0.85), alpha_grid=(1.3, 1.6, 2.0), n_len=2048)
    jax.block_until_ready(make_key(0))

    _fig, _axes = plt.subplots(1, 4, figsize=(13.8, 3.5), constrained_layout=True)
    _panels = [
        ("L² DFA Bias", _atlas["dfa_bias"]),
        ("db3 Wavelet Bias", _atlas["wav_bias"]),
        ("Besov/FLOM (p=0.6)", _atlas["flom_bias"]),
        ("Equinox Neural Bias", _atlas["neural_bias"]),
    ]
    for _ax, (_title, _mat) in zip(_axes, _panels, strict=True):
        _im = _ax.imshow(_mat, vmin=-0.30, vmax=0.30, cmap="coolwarm", origin="lower")
        _ax.set_xticks(range(3), [f"{a:.1f}" for a in _atlas["alpha_grid"]])
        _ax.set_yticks(range(3), [f"{h:.2f}" for h in _atlas["h_grid"]])
        _ax.set_xlabel("Stability α")
        _ax.set_ylabel("Hurst H")
        _ax.set_title(_title, fontsize=9)
        for _r in range(3):
            for _c in range(3):
                _ax.text(_c, _r, f"{_mat[_r, _c]:+.2f}", ha="center", va="center", fontsize=8)
    _fig.colorbar(_im, ax=_axes, shrink=0.82, pad=0.02, label="Bias (Ĥ - H)")
    _plot = mo.as_html(_fig)
    plt.close(_fig)

    _pt = _atlas["perturbations"]
    _note = mo.md(
        "\n\n".join(
            [
                "#### What Is Happening in This Graph?",
                f"**Deterministic Atlas Checksum (`atlas_sha256`):** `{_atlas['atlas_sha256']}`",
                (
                    "| Perturbation (`H=0.75`) | Classical `L²` DFA | `db3` Log-Abs Wavelet | Besov/FLOM (`p=0.6`) |\n"
                    "| :--- | :---: | :---: | :---: |\n"
                    f"| **Linear trend (`0.04·t`)** | `{_pt['trended_fgn_H075']['dfa']:.3f}` | `{_pt['trended_fgn_H075']['db3_wav']:.3f}` | `{_pt['trended_fgn_H075']['besov_flom']:.3f}` |\n"
                    f"| **1% heavy outliers (`+25`)** | `{_pt['outlier_fgn_H075']['dfa']:.3f}` | `{_pt['outlier_fgn_H075']['db3_wav']:.3f}` | `{_pt['outlier_fgn_H075']['besov_flom']:.3f}` |"
                ),
                (
                    "Classical $L^2$ DFA shows negative bias (blue) in the heavy-tailed upper-left corner ($\\alpha = 1.3, H = 0.85$) "
                    "and spikes under outliers, while `db3` log-absolute wavelet, Besov/FLOM ($p = 0.6$), and the Equinox neural estimator "
                    "remain balanced across $(H, \\alpha)$ and immune to linear drift."
                ),
            ]
        )
    )
    mo.vstack([_plot, _note])
    return


@app.cell
def _(mo):
    audit_btn = mo.ui.run_button(label="Run 6-Regime Blind Recovery Audit & Track Cert Check")
    mo.vstack([mo.md("### Step 2 — Blind Synthetic Recovery Audit & OB 3.0 Certificate Dry-Run"), audit_btn])
    return (audit_btn,)


@app.cell
def _(
    audit_btn,
    dag_json,
    make_key,
    mo,
    run_blind_synthetic_recovery_audit,
    verify_diagnostics_track_certificate,
):
    mo.stop(not audit_btn.value, mo.md("*Click **Run 6-Regime Blind Recovery Audit & Track Cert Check**.*"))
    _audit = run_blind_synthetic_recovery_audit(make_key(314))
    _cert = verify_diagnostics_track_certificate(dag_json)

    _rows = "\n".join(
        f"| `{r['case_id']}` | `{r['true_regime']}` | `{r['predicted_regime']}` | `{'PASS' if r['matched'] else 'FAIL'}` | `{r['h_wav']:.2f}` | `{r['d_hat']:+.2f}` | `{r['sigma_mr']:.2f}` |"
        for r in _audit["records"]
    )
    _md = mo.md(
        "\n\n".join(
            [
                f"#### Blind Synthetic Recovery Score: **`{_audit['n_correct']}/{_audit['n_total']}`** (`{_audit['accuracy']:.0%}`) · Mimicry Rejected: **`{_audit['mimicry_rejected']}`**",
                (
                    "| Case ID | True Hidden Regime | Blind Predicted Regime | Match | $\\hat{H}_{\\text{wav}}$ | $\\hat{d}$ | $\\hat{\\sigma}_{\\text{MR}}$ |\n"
                    "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |\n"
                    f"{_rows}"
                ),
                (
                    "#### Track 3 Certificate Integration (`applied_practitioner_diagnostics`)\n"
                    f"- **Credential ID:** `{_cert['credential_id']}`  \n"
                    f"- **Modules Verified:** `{', '.join(_cert['required_modules'])}`  \n"
                    f"- **SHA-256 Match & OB 3.0 Schema Valid:** **`{_cert['sha256_match']}`** (`{_cert['credential_sha256'][:20]}...`)"
                ),
                (
                    "#### Limitations & Negative Results\n"
                    "- Finite-sample variance rises sharply for $\\alpha \\le 1.2$; FFT-LFSM truncates long-memory tails at `trunc`.\n"
                    "- Exponential rejection does not imply a true power law when a truncated lognormal fits comparably.\n"
                    "- Amortized Equinox NPE can extrapolate poorly outside the training prior box; Phase 1 credentials use honest `local_sha256_manifest` verification (no fake KMS signature)."
                ),
            ]
        )
    )
    _md
    return


@app.cell
def _(mo):
    mo.md("""
    ### Step 3 — Verification CLI

    ```bash
    JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v tests/test_m13_assessments.py modules/M13-capstone-dependency-atlas/tests/test_m13.py
    uv run --frozen python scripts/verify_certificate.py --dry-run-issue --tier applied_practitioner_diagnostics --dag curriculum/dag.json
    ```
    """)
    return


if __name__ == "__main__":
    app.run()
