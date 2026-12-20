"""Interactive Marimo workbook for M0: Entry Diagnostic & Calibration.

Pure Python + NumPy + Matplotlib (zero JAX imports; matches curriculum/dag.yaml).
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import yaml

    from dpp_core.diagnostic import (
        DEFAULT_STRAND_MAP,
        build_diagnostic_report,
        normalize_rows_logsumexp,
        pairwise_squared_distances,
        score_diagnostic_mcqs,
        symmetric_spectral_check,
        write_diagnostic_report,
    )

    mod_dir = Path(__file__).resolve().parents[1]
    mcqs_data = yaml.safe_load((mod_dir / "assessments" / "mcqs.yaml").read_text(encoding="utf-8"))
    return (
        DEFAULT_STRAND_MAP,
        build_diagnostic_report,
        json,
        mcqs_data,
        mo,
        mod_dir,
        normalize_rows_logsumexp,
        np,
        pairwise_squared_distances,
        plt,
        score_diagnostic_mcqs,
        symmetric_spectral_check,
        write_diagnostic_report,
    )


@app.cell
def _(mo):
    mo.md("""
    # M0 — Entry Diagnostic & Calibration

    **Stack:** Pure Python + NumPy (no JAX required yet).  
    **Step 1:** Answer all 12 distractor-mapped MCQs to generate your remediation profile (`M1`, `M2`, or `M1+M2`).  
    **Step 2:** Explore the numerical calibration traps (Cauchy LLN failure & finite-difference cancellation V-curve vs. complex-step).
    """)
    return


@app.cell
def _(DEFAULT_STRAND_MAP, mcqs_data, mo):
    track_picker = mo.ui.dropdown(
        options=["full_research", "sciml_modeling", "regularity_diagnostics"],
        value="full_research",
        label="Target track (SRL contract)",
    )
    weekly_hours = mo.ui.slider(2, 20, step=1, value=8, label="Committed study hours / week")
    learner_id = mo.ui.text(value="local-learner", label="Learner ID")

    _strand_labels = {
        "analysis": "Analysis & Improper Integrals",
        "linear_algebra": "Linear Algebra & Conditioning",
        "probability": "Probability & Tail Intuition",
        "python_numpy": "Python / NumPy Hygiene",
    }

    radios = mo.ui.dictionary(
        {
            _item["id"]: mo.ui.radio(options=["A", "B", "C", "D"], inline=True, label="Your answer:")
            for _item in mcqs_data["items"]
        }
    )
    _blocks = []
    for _item in mcqs_data["items"]:
        _strand_key = DEFAULT_STRAND_MAP.get(_item["objective_ref"], _item["objective_ref"])
        _strand_name = _strand_labels.get(_strand_key, _strand_key)
        _opt_lines = "\n".join(
            f"- **{k}.** {v['text']}" for k, v in _item["options"].items()
        )
        _card = mo.md(
            "\n\n".join(
                [
                    "---",
                    f"**{_item['id']}** *(Strand: {_strand_name} · `{_item['objective_ref']}`)*",
                    _item["stem"],
                    _opt_lines,
                ]
            )
        )
        _blocks.append(mo.vstack([_card, radios[_item["id"]]], gap=0.25))

    score_btn = mo.ui.run_button(label="Score Diagnostic & Compute Routing Profile")
    mo.vstack(
        [
            mo.md("### Step 1 — 12-Item Entry Diagnostic"),
            learner_id,
            track_picker,
            weekly_hours,
            *_blocks,
            mo.md("---"),
            score_btn,
        ]
    )
    return learner_id, radios, score_btn, track_picker, weekly_hours


@app.cell
def _(
    build_diagnostic_report,
    json,
    learner_id,
    mcqs_data,
    mo,
    mod_dir,
    normalize_rows_logsumexp,
    np,
    pairwise_squared_distances,
    plt,
    radios,
    score_btn,
    score_diagnostic_mcqs,
    symmetric_spectral_check,
    track_picker,
    weekly_hours,
    write_diagnostic_report,
):
    mo.stop(
        not score_btn.value,
        mo.md("*Answer the 12 questions above and click **Score Diagnostic & Compute Routing Profile**.*"),
    )
    _answers = {k: v for k, v in radios.value.items() if v is not None}
    _summary = score_diagnostic_mcqs(mcqs_data, _answers)

    # Run lightweight reference sanity checks so the report schema is complete.
    _d2 = pairwise_squared_distances(np.array([[0.0, 0.0], [3.0, 4.0]]), np.array([[0.0, 0.0]]))
    _sm = normalize_rows_logsumexp(np.array([[1000.0, 1001.0]]))
    _spec = symmetric_spectral_check(np.array([[2.0, 0.5], [0.5, 1.0]]))
    _coding_ok = {
        "array_broadcasting": bool(np.allclose(_d2, [[0.0], [25.0]]) and np.allclose(np.sum(_sm, axis=1), [1.0])),
        "eigendecomposition_sanity": bool(_spec["is_spd"] and _spec["reconstruction_rel_error"] < 1e-12),
    }

    _report = build_diagnostic_report(
        learner_id=learner_id.value or "local-learner",
        mcq_summary=_summary,
        coding_checks=_coding_ok,
        track_interest=track_picker.value,
        weekly_hours=int(weekly_hours.value),
    )
    write_diagnostic_report(_report, mod_dir / "diagnostic_report.json")
    _report_json = json.dumps(_report, indent=2, ensure_ascii=False) + "\n"
    _download_btn = mo.download(
        data=_report_json,
        filename="diagnostic_report.json",
        mimetype="application/json",
        label="Download diagnostic_report.json",
    )

    _strands = list(_report["strand_scores"].keys())
    _vals = [_report["strand_scores"][s] for s in _strands]
    _fig, _ax = plt.subplots(figsize=(6.4, 3.0))
    _colors = ["#2ea44f" if v >= 0.75 else "#dc2626" for v in _vals]
    _ax.bar(_strands, _vals, color=_colors)
    _ax.axhline(0.75, color="#334155", ls="--", label="Pass gate (0.75)")
    _ax.axhline(0.85, color="#2563eb", ls=":", label="Reading-bypass bar (0.85)")
    _ax.set_ylim(0.0, 1.05)
    _ax.set_ylabel("Score")
    _ax.set_title(f"M0 Strand Profile — Recommended Entry: {_report['routing']['recommended_entry']}")
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    _chart = mo.as_html(_fig)
    plt.close(_fig)

    if _report["triggered_misconceptions"]:
        _misc_lines = "\n".join(
            f"- **`{m['misconception_id']}`** (`{m['item_id']}`, strand `{m['strand']}`): {m['feedback']}"
            for m in _report["triggered_misconceptions"]
        )
    else:
        _misc_lines = "- *None triggered — clean sweep!*"

    _summary_md = mo.md(
        "\n\n".join(
            [
                (
                    f"**Overall MCQ Score:** `{_summary['n_correct']}/{_summary['n_total']}` "
                    f"(`{_report['mcq_score']:.1%}`) · **Recommended Entry:** "
                    f"`{_report['routing']['recommended_entry']}` · **Reading-Bypass Eligible:** "
                    f"`{_report['routing']['reading_bypass_eligible']}`  \n"
                    f"Saved locally as `diagnostic_report.json` (`report_sha256={_report['report_sha256'][:16]}...`)."
                ),
                "#### Triggered Misconceptions & Targeted Remediation",
                _misc_lines,
            ]
        )
    )

    mo.vstack(
        [
            _chart,
            _summary_md,
            _download_btn,
        ]
    )
    return


@app.cell
def _(mo):
    seed_slider = mo.ui.slider(0, 99, step=1, value=7, label="PRNG seed")
    n_samples_slider = mo.ui.slider(500, 10000, step=500, value=4000, label="Cauchy/Gaussian sample size N")
    trap_btn = mo.ui.run_button(label="Run Numerical Calibration Traps")
    mo.vstack([mo.md("### Step 2 — PRIMM Numerical Traps Explorer"), seed_slider, n_samples_slider, trap_btn])
    return n_samples_slider, seed_slider, trap_btn


@app.cell
def _(mo, n_samples_slider, np, plt, seed_slider, trap_btn):
    mo.stop(
        not trap_btn.value,
        mo.md("*Predict what happens to the Cauchy running mean and the `float32` vs. `float64` derivative error curve, then click **Run Numerical Calibration Traps**.*"),
    )
    _rng = np.random.default_rng(int(seed_slider.value))
    _n = int(n_samples_slider.value)
    _idx = np.arange(1, _n + 1, dtype=np.float64)
    _gauss_mean = np.cumsum(_rng.standard_normal(_n)) / _idx
    _cauchy_mean = np.cumsum(_rng.standard_cauchy(_n)) / _idx

    _x0 = 1.5
    _exact = np.exp(_x0) * (np.sin(_x0) + np.cos(_x0))

    def _f(x):
        return np.exp(x) * np.sin(x)

    _hs = np.logspace(-12, -1, 24)
    _err_f32 = np.array([abs((_f(np.float32(_x0 + h)) - _f(np.float32(_x0))) / np.float32(h) - _exact) for h in _hs])
    _err_f64 = np.array([abs((_f(_x0 + h) - _f(_x0)) / h - _exact) for h in _hs])
    _err_cs = np.array([abs(np.imag(_f(_x0 + 1j * h)) / h - _exact) for h in _hs])

    _fig, _axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    _axes[0].plot(_idx, _cauchy_mean, label="Cauchy(0,1) running mean", color="#dc2626", lw=1.2)
    _axes[0].plot(_idx, _gauss_mean, label="Normal(0,1) running mean", color="#2563eb", lw=1.4)
    _axes[0].axhline(0.0, color="k", ls=":", lw=0.8)
    _axes[0].set_xlabel("Sample size N")
    _axes[0].set_ylabel("Running sample mean")
    _axes[0].set_title("LLN Failure Under Infinite Moments")
    _axes[0].legend(fontsize=8)
    _axes[0].grid(alpha=0.3)

    _axes[1].loglog(_hs, np.maximum(_err_f32, 1e-17), "o-", ms=3.5, color="#f97316", label="Forward diff (float32)")
    _axes[1].loglog(_hs, np.maximum(_err_f64, 1e-17), "s-", ms=3.5, color="#2563eb", label="Forward diff (float64)")
    _axes[1].loglog(_hs, np.maximum(_err_cs, 1e-17), "^--", ms=3.5, color="#16a34a", label="Complex step (complex128)")
    _axes[1].set_xlabel("Step size h")
    _axes[1].set_ylabel("Absolute derivative error")
    _axes[1].set_title("Cancellation V-Curve vs. Complex Step")
    _axes[1].legend(fontsize=8)
    _axes[1].grid(alpha=0.3, which="both")
    _fig.tight_layout()
    _trap_plot = mo.as_html(_fig)
    plt.close(_fig)

    mo.vstack(
        [
            _trap_plot,
            mo.md(
                """
                #### What Is Happening in These Graphs?

                1. **Left — LLN failure:** The Gaussian running mean shrinks cleanly to `0` at rate $O(N^{-1/2})$. The Cauchy running mean suffers sudden giant jumps no matter how large $N$ grows, because $\\bar{X}_N \\stackrel{d}{=} \\mathrm{Cauchy}(0, 1)$ for every $N$.
                2. **Right — Precision floor:** Finite differences fall as $O(h)$ until subtractive cancellation $O(\\varepsilon_{\\text{mach}}/h)$ takes over, stalling near **`1e-4`** in `float32` and **`1e-8`** in `float64`. Complex step (`Im[f(x+ih)]/h`) avoids subtraction altogether and reaches full machine precision (`~1e-15`).
                """
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ### Step 3 — Coding Lab Verification

    Implement the pure-NumPy helpers in `labs/starter/lab_stub.py`, then verify:
    ```bash
    DPP_GRADE_STARTER=1 uv run --frozen pytest -v modules/M00-entry-diagnostic/tests/test_m00.py
    ```
    """)
    return


if __name__ == "__main__":
    app.run()
