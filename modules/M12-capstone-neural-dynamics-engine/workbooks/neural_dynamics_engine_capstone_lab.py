"""Interactive Marimo workbook for M12: Capstone A — Fractional & Heavy-Tailed Neural Dynamics Engine."""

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

    from dpp_core.engine import (
        generate_reproducible_paper_figures,
        verify_sciml_and_fellow_certificates,
    )
    from dpp_core.prng import capture_runtime_metadata

    dag_json = Path(__file__).resolve().parents[3] / "curriculum" / "dag.json"
    return (
        capture_runtime_metadata,
        dag_json,
        generate_reproducible_paper_figures,
        jr,
        mo,
        np,
        plt,
        verify_sciml_and_fellow_certificates,
    )


@app.cell
def _(capture_runtime_metadata, mo):
    _meta = capture_runtime_metadata()
    mo.md(
        "\n\n".join(
            [
                "# M12 Capstone A — Fractional & Heavy-Tailed Neural Dynamics Engine",
                (
                    f"**Runtime:** JAX `{_meta['jax_version']}` · backend `{_meta['default_backend']}` · "
                    f"`x64={_meta['x64_enabled']}`  \n"
                    "**Pedagogy:** Step 0 Defense Gates Drawer → Step 1 Unified M2/M4/M7/M8 Suite & `figures_sha256` → "
                    "Step 2 Multi-Tier Open Badges 3.0 Verification."
                ),
            ]
        )
    )
    return


@app.cell
def _(mo):
    _bypass = mo.accordion(
        {
            "Step 0 — Capstone Defense Gates & Cross-Module Invariants (Click to expand)": mo.md(
                r"""
                **Capstone A (`M12`)** unites Track 2 (`M2` custom-VJP IFT, `M4` L-stable stiff solvers, `M7` GL FFT
                custom VJP & Stynes graded-L1 Caputo solver, and `M8` Nolan $S^0$ `LevyNeuralSDE` + ECF/FLOM loss +
                `jump_girsanov_guard`) while keeping `dpp_core.__init__` JAX-free for `M00`.

                **Notation:** Keep $\beta \in (0, 1]$ (fractional memory order) strictly distinct from $\alpha \in (0, 2]$
                (Lévy tail index). Capstone review requires `rubric_min_score >= 0.85`, both `self_audit` and
                `independent_or_panel_rubric_review`, and all three required paper sections.
                """
            )
        }
    )
    _bypass
    return


@app.cell
def _(mo):
    step1_btn = mo.ui.run_button(label="Run Unified Engine Suite & Paper Artifacts")
    mo.vstack([mo.md("### Step 1 — Cross-Module Verification & Reproducible Paper Figures"), step1_btn])
    return (step1_btn,)


@app.cell
def _(generate_reproducible_paper_figures, jr, mo, np, plt, step1_btn):
    mo.stop(not step1_btn.value, mo.md("*Click **Run Unified Engine Suite & Paper Artifacts**.*"))
    _r1 = generate_reproducible_paper_figures(jr.key(2026))
    _r2 = generate_reproducible_paper_figures(jr.key(2026))
    _s = _r1["suite"]
    _match = _r1["figures_sha256"] == _r2["figures_sha256"]

    _fig, _axes = plt.subplots(1, 2, figsize=(10.2, 3.5), constrained_layout=True)
    _axes[0].plot(_r1["relaxation_ts"], _r1["relaxation_us"], color="#2563eb", lw=2.0, label="Caputo L1 (β=0.5, graded)")
    _axes[0].plot(_r1["relaxation_ts"], np.exp(-_r1["relaxation_ts"]), "k--", lw=1.4, label="Classical exp(-t) (β=1)")
    _axes[0].set_title("Engine Fractional Relaxation Trajectory")
    _axes[0].set_xlabel("t")
    _axes[0].set_ylabel("u(t)")
    _axes[0].legend(fontsize=8)
    _axes[0].grid(alpha=0.3)

    _axes[1].hist(np.clip(_r1["levy_terminal_samples"], -3.0, 3.0), bins=20, density=True, color="#16a34a", alpha=0.72, edgecolor="white")
    _axes[1].set_title("LevyNeuralSDE Terminal Samples (α=1.45, clipped)")
    _axes[1].set_xlabel("x(1)")
    _axes[1].set_ylabel("Density")
    _axes[1].grid(alpha=0.25)
    _plot = mo.as_html(_fig)
    plt.close(_fig)

    _summary = mo.md(
        "\n\n".join(
            [
                "#### Unified M2 / M4 / M7 / M8 Verification Suite",
                (
                    "| Module / Invariant | Measured Value | Gate |\n"
                    "| :--- | :---: | :--- |\n"
                    f"| M2 IFT vs. complex-step | `{_s['m2_ift_abs_err']:.2e}` | `< 1e-9` |\n"
                    f"| M4 Euler vs. Kvaerno3 | `{_s['m4_euler_err']:.2e}` vs. `{_s['m4_kvaerno3_err']:.2e}` | Blowup vs. `< 1e-4` |\n"
                    f"| M7 GL FFT vs. Direct | `{_s['m7_fft_direct_err']:.2e}` | `< 1e-11` |\n"
                    f"| M7 Custom VJP $\\beta$ err | `{_s['m7_vjp_beta_err']:.2e}` | `< 1e-6` |\n"
                    f"| M7 L1 slopes (u / graded) | `{_s['m7_order_uniform']:.2f}` / `{_s['m7_order_graded']:.2f}` | Gain `> 0.5` |\n"
                    f"| M8 Guard & ECF/FLOM grad | `blocked={_s['m8_girsanov_blocked']}`, `finite={_s['m8_ecf_grad_finite']}` | Both `True` |"
                ),
                (
                    f"**Deterministic digest match:** `{_match}` (`all_passed={_s['all_passed']}`)  \n"
                    f"**`figures_sha256`:** `{_r1['figures_sha256']}`"
                ),
            ]
        )
    )
    mo.vstack([_plot, _summary])
    return


@app.cell
def _(mo):
    step2_btn = mo.ui.run_button(label="Verify Open Badges 3.0 Certificate Tiers")
    mo.vstack([mo.md("### Step 2 — Offline Multi-Tier OB 3.0 Credential Verification"), step2_btn])
    return (step2_btn,)


@app.cell
def _(dag_json, mo, step2_btn, verify_sciml_and_fellow_certificates):
    mo.stop(not step2_btn.value, mo.md("*Click **Verify Open Badges 3.0 Certificate Tiers**.*"))
    _certs = verify_sciml_and_fellow_certificates(dag_json)
    _rows = "\n".join(
        f"| `{tid}` | `{info['eligible']}` | `{info['sha256_match']}` | `{', '.join(info['earned_endorsements']) or 'none'}` |"
        for tid, info in _certs.items()
    )
    mo.md(
        "\n\n".join(
            [
                "#### Open Badges 3.0 Verification Matrix (`curriculum/dag.json`)",
                (
                    "| Tier ID | Eligible | SHA-256 Match | Endorsements |\n"
                    "| :--- | :---: | :---: | :--- |\n"
                    f"{_rows}"
                ),
            ]
        )
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ### Step 3 — Coding Lab & Full-Curriculum Verification

    ```bash
    DPP_GRADE_STARTER=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v modules/M12-capstone-neural-dynamics-engine/tests/test_m12.py
    make ci test-all lint cert-dry-run
    ```
    """)
    return


if __name__ == "__main__":
    app.run()
