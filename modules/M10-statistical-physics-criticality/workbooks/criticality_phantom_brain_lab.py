"""Interactive Marimo workbook for M10: Statistical Physics, Criticality & Neural Dynamics."""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import jax

    jax.config.update("jax_enable_x64", True)
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    from dpp_core.prng import capture_runtime_metadata, make_key
    from dpp_core.simulators.phantom_brain_wrapper import (
        PhantomBrainParams,
        criticality_mimicry_audit,
        csn_powerlaw_audit,
        estimate_branching_naive_and_mr,
        extract_avalanches,
        simulate_phantom_brain,
    )

    return (
        PhantomBrainParams,
        capture_runtime_metadata,
        criticality_mimicry_audit,
        csn_powerlaw_audit,
        estimate_branching_naive_and_mr,
        extract_avalanches,
        jax,
        make_key,
        mo,
        np,
        plt,
        simulate_phantom_brain,
    )


@app.cell
def _(capture_runtime_metadata, mo):
    _meta = capture_runtime_metadata()
    mo.md(
        "\n\n".join(
            [
                "# M10 Interactive Lab — Criticality, Subsampling Bias & CSN Mimicry Audit",
                (
                    f"**Runtime:** JAX `{_meta['jax_version']}` · backend `{_meta['default_backend']}` · "
                    f"`x64={_meta['x64_enabled']}`  \n"
                    "**Pedagogy:** Step 0 MR Theory Drawer → Step 1 PRIMM Subsampling Illusion (`p_obs=1.0` vs. `0.05`) → "
                    "Step 2 Interactive $(\\sigma, p_{\\text{obs}}, \\alpha)$ CSN & Mimicry Explorer."
                ),
            ]
        )
    )
    return


@app.cell
def _(mo):
    _bypass = mo.accordion(
        {
            "Step 0 — Expertise-Reversal Bypass & Wilting–Priesemann MR Derivation (Click to expand)": mo.md(
                r"""
                Under binomial subsampling $a_t \sim \mathrm{Binomial}(A_t, p_{\text{obs}})$:
                $$r_0^{\text{obs}} = p_{\text{obs}}^2 \operatorname{Var}(A) + p_{\text{obs}}(1 - p_{\text{obs}})\mathbb{E}[A], \qquad r_k^{\text{obs}} = p_{\text{obs}}^2 \operatorname{Var}(A)\,\sigma^k \quad (k \ge 1).$$
                Skipping $k = 0$ and regressing $\log r_k^{\text{obs}} = \log b + k\log\hat{\sigma}_{\text{MR}}$ recovers $\sigma$ without knowing $p_{\text{obs}}$.
                """
            )
        }
    )
    _bypass
    return


@app.cell
def _(mo):
    sub_btn = mo.ui.run_button(label="Run Subsampling Bias Illusion (p_obs=1.0 vs 0.05)")
    mo.vstack([mo.md("### Step 1 — PRIMM Subsampling Bias: True $\\sigma = 0.95$"), sub_btn])
    return (sub_btn,)


@app.cell
def _(
    PhantomBrainParams,
    estimate_branching_naive_and_mr,
    jax,
    make_key,
    mo,
    np,
    plt,
    simulate_phantom_brain,
    sub_btn,
):
    mo.stop(not sub_btn.value, mo.md("*Click **Run Subsampling Bias Illusion (p_obs=1.0 vs 0.05)**.*"))
    _sim = simulate_phantom_brain(
        make_key(42),
        12000,
        PhantomBrainParams(sigma=0.95, beta=1.0, alpha=2.0, drive_rate=2.0, subsampling_frac=0.05),
    )
    jax.block_until_ready((_sim["true_activity"], _sim["observed_activity"]))
    _full_res = estimate_branching_naive_and_mr(_sim["true_activity"], max_lag=15)
    _sub_res = estimate_branching_naive_and_mr(_sim["observed_activity"], max_lag=15)

    _fig, _axes = plt.subplots(1, 2, figsize=(10.0, 3.5))
    _lags = np.arange(1, 16)
    _axes[0].semilogy(_lags, np.maximum(_full_res["r_k"][1:], 1e-6), "o-", label="Full (p_obs=1.0)")
    _axes[0].semilogy(_lags, np.maximum(_sub_res["r_k"][1:], 1e-6), "s-", label="Subsampled (p_obs=0.05)")
    _axes[0].set_title("Log Autocovariance r_k (k >= 1 Skips Shot-Noise Spike)")
    _axes[0].set_xlabel("Lag k")
    _axes[0].set_ylabel("r_k (log scale)")
    _axes[0].legend(fontsize=8)
    _axes[0].grid(alpha=0.3, which="both")

    _labels = ["Naive (Full)", "MR (Full)", "Naive (p=0.05)", "MR (p=0.05)"]
    _vals = [_full_res["sigma_naive"], _full_res["sigma_mr"], _sub_res["sigma_naive"], _sub_res["sigma_mr"]]
    _colors = ["#2563eb", "#16a34a", "#dc2626", "#16a34a"]
    _axes[1].bar(_labels, _vals, color=_colors)
    _axes[1].axhline(0.95, color="k", ls="--", label="True σ = 0.95")
    _axes[1].set_ylim(0.0, 1.1)
    _axes[1].set_ylabel("Estimated σ")
    _axes[1].set_title("Naive Collapse vs. MR Invariance")
    _axes[1].legend(fontsize=8)
    _axes[1].grid(alpha=0.3, axis="y")
    _fig.tight_layout()
    _plot = mo.as_html(_fig)
    plt.close(_fig)

    _summary = mo.md(
        "\n\n".join(
            [
                "#### What Is Happening in This Graph?",
                (
                    "| Observation | Naive Lag-1 $\\hat{\\sigma}_{\\text{naive}}$ | MR Estimator $\\hat{\\sigma}_{\\text{MR}}$ | True $\\sigma$ |\n"
                    "| :--- | :---: | :---: | :---: |\n"
                    f"| **Full ($p_{{\\text{{obs}}}}=1.0$)** | `{_full_res['sigma_naive']:.3f}` | `{_full_res['sigma_mr']:.3f}` | `0.950` |\n"
                    f"| **Subsampled ($p_{{\\text{{obs}}}}=0.05$)** | `{_sub_res['sigma_naive']:.3f}` | `{_sub_res['sigma_mr']:.3f}` | `0.950` |"
                ),
                (
                    "1. **Left:** Both curves decay with **identical slope** $\\log\\sigma$ for $k \\ge 1$, shifted only vertically by $p_{\\text{obs}}^2$.\n"
                    "2. **Right:** Naive lag-1 collapses dramatically under `p_obs=0.05` due to $k=0$ shot noise, while the green MR bars stay anchored near `0.95`."
                ),
            ]
        )
    )
    mo.vstack([_plot, _summary])
    return


@app.cell
def _(mo):
    sigma_slider = mo.ui.slider(0.4, 0.98, step=0.02, value=0.96, label="Branching ratio σ")
    pobs_slider = mo.ui.slider(0.05, 1.0, step=0.05, value=0.25, label="Subsampling fraction p_obs")
    alpha_slider = mo.ui.slider(1.2, 2.0, step=0.2, value=2.0, label="Drive tail index α (2.0 = Poisson)")
    audit_btn = mo.ui.run_button(label="Run CSN Avalanche & Mimicry Audit")
    mo.vstack([mo.md("### Step 2 — Interactive $(\\sigma, p_{\\text{obs}}, \\alpha)$ CSN & Mimicry Audit"), sigma_slider, pobs_slider, alpha_slider, audit_btn])
    return alpha_slider, audit_btn, pobs_slider, sigma_slider


@app.cell
def _(
    PhantomBrainParams,
    alpha_slider,
    audit_btn,
    criticality_mimicry_audit,
    csn_powerlaw_audit,
    extract_avalanches,
    jax,
    make_key,
    mo,
    np,
    plt,
    pobs_slider,
    sigma_slider,
    simulate_phantom_brain,
):
    mo.stop(not audit_btn.value, mo.md("*Adjust parameters and click **Run CSN Avalanche & Mimicry Audit**.*"))
    _sig = float(sigma_slider.value)
    _po = float(pobs_slider.value)
    _al = float(alpha_slider.value)
    _sim = simulate_phantom_brain(
        make_key(101),
        10000,
        PhantomBrainParams(sigma=_sig, beta=1.0, alpha=_al, drive_rate=1.0, subsampling_frac=_po),
    )
    jax.block_until_ready(_sim["observed_activity"])
    _obs = np.asarray(_sim["observed_activity"])
    _thresh = float(np.median(_obs))
    _av = extract_avalanches(_obs, threshold=_thresh)
    _sizes = _av["sizes"]
    _audit = criticality_mimicry_audit(make_key(202), _obs)

    _fig, _ax = plt.subplots(figsize=(6.8, 3.5))
    if _sizes.size >= 25:
        _csn = csn_powerlaw_audit(_sizes)
        _s_sorted = np.sort(_sizes[_sizes >= _csn["x_min"]])
        _ccdf = 1.0 - np.arange(_s_sorted.size) / float(_s_sorted.size)
        _ax.loglog(_s_sorted, np.maximum(_ccdf, 1e-4), "o", ms=3, color="#2563eb", label="Empirical avalanche CCDF")
        _fit = np.power(_s_sorted / _csn["x_min"], -(_csn["tau_hat"] - 1.0))
        _ax.loglog(_s_sorted, _fit, "k--", label=f"CSN MLE τ̂ = {_csn['tau_hat']:.2f}")
        _csn_text = (
            f"CSN MLE $\\hat{{\\tau}} = {_csn['tau_hat']:.2f}$ ($x_{{\\min}}={_csn['x_min']:.1f}$, $n={int(_csn['n_tail'])}$), "
            f"Vuong LLR vs. Exp = `{_csn['llr_vs_exp']:+.2f}` ($p={_csn['p_vs_exp']:.3g}$), "
            f"vs. Lognorm = `{_csn['llr_vs_lognorm']:+.2f}` ($p={_csn['p_vs_lognorm']:.3g}$)."
        )
    else:
        _ax.text(0.5, 0.5, f"Only {_sizes.size} avalanches above median", ha="center", va="center")
        _csn_text = f"Only `{_sizes.size}` avalanches extracted above median — raise duration or adjust threshold."
    _ax.set_xlabel("Avalanche size S")
    _ax.set_ylabel("P(S >= s)")
    _ax.set_title(f"Avalanche Tail CCDF (σ={_sig:.2f}, p_obs={_po:.2f}, α={_al:.1f})")
    _ax.legend(fontsize=8)
    _ax.grid(alpha=0.3, which="both")
    _fig.tight_layout()
    _plot2 = mo.as_html(_fig)
    plt.close(_fig)

    _note2 = mo.md(
        "\n\n".join(
            [
                "#### What Is Happening in This Graph?",
                _csn_text,
                (
                    f"- **Unified Mimicry Audit Label:** `{_audit['label']}`  \n"
                    f"- **MR vs Naive:** $\\hat{{\\sigma}}_{{\\text{{MR}}}} = {_audit['sigma_mr']:.3f}$ vs. $\\hat{{\\sigma}}_{{\\text{{naive}}}} = {_audit['sigma_naive']:.3f}$  \n"
                    f"- **Shuffle Check (M9):** $\\hat{{H}}_{{\\text{{orig}}}} = {_audit['h_orig']:.3f}$, $\\hat{{H}}_{{\\text{{shuf}}}} = {_audit['h_shuffled']:.3f}$, $\\hat{{d}} = {_audit['d_hat']:+.3f}$."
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
    DPP_GRADE_STARTER=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v modules/M10-statistical-physics-criticality/tests/test_m10.py
    ```
    """)
    return


if __name__ == "__main__":
    app.run()
