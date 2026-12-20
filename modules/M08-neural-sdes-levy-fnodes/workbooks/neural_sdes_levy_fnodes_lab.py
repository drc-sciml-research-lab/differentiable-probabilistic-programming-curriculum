"""Interactive Marimo workbook for M8: Neural SDEs, CDEs, Levy-SDEs & Fractional Neural Models."""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import jax.random as jr
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    from dpp_core.neural_dynamics import (
        ecf_flom_loss,
        euler_maruyama_order_study,
        jump_girsanov_guard,
        run_anomalous_diffusion_ablation,
    )
    from dpp_core.prng import capture_runtime_metadata
    from dpp_core.processes import sample_alpha_stable

    return (
        capture_runtime_metadata,
        ecf_flom_loss,
        euler_maruyama_order_study,
        jax,
        jnp,
        jr,
        jump_girsanov_guard,
        mo,
        np,
        plt,
        run_anomalous_diffusion_ablation,
        sample_alpha_stable,
    )


@app.cell
def _(capture_runtime_metadata, mo):
    _meta = capture_runtime_metadata()
    mo.md(
        "\n\n".join(
            [
                "# M8 Interactive Lab — Neural SDEs, Lévy-SDEs & Caputo fNODEs",
                (
                    f"**Runtime:** JAX `{_meta['jax_version']}` · backend `{_meta['default_backend']}` · "
                    f"`x64={_meta['x64_enabled']}`  \n"
                    "**Pedagogy:** Step 0 Girsanov & Scaling Drawer → Step 1 PRIMM Strong/Weak Orders & Guard → "
                    "Step 2 Anomalous-Diffusion Architecture Ablation."
                ),
            ]
        )
    )
    return


@app.cell
def _(mo):
    _bypass = mo.accordion(
        {
            "Step 0 — Stochastic Convergence, Girsanov Guard & ECF/FLOM Drawer (Click to expand)": mo.md(
                r"""
                **Strong vs. weak orders:** On coupled Itô GBM paths, Euler-Maruyama attains strong $L^2$ order $0.5$
                and weak expectation order $1.0$.

                **Measure singularity & ECF/FLOM:** Brownian Girsanov path-space KL assumes equivalence to Wiener
                measure. For $\alpha$-stable Lévy jumps ($\alpha < 2$, increments scaled by $\Delta t^{1/\alpha}$),
                path laws are mutually singular with Wiener measure, so `jump_girsanov_guard` raises `ValueError`.
                Training instead pairs bounded empirical characteristic functions (ECF) with smoothed FLOM
                $(x^2 + \varepsilon^2)^{p/2}$ ($p < \alpha$).
                """
            )
        }
    )
    _bypass
    return


@app.cell
def _(mo):
    step1_btn = mo.ui.run_button(label="Run Strong/Weak Orders & Girsanov/ECF Audit")
    mo.vstack([mo.md("### Step 1 — PRIMM: Coupled Antithetic GBM Orders & $\\alpha=1.3$ Loss Gradcheck"), step1_btn])
    return (step1_btn,)


@app.cell
def _(
    ecf_flom_loss,
    euler_maruyama_order_study,
    jax,
    jnp,
    jr,
    jump_girsanov_guard,
    mo,
    sample_alpha_stable,
    step1_btn,
):
    mo.stop(not step1_btn.value, mo.md("*Click **Run Strong/Weak Orders & Girsanov/ECF Audit**.*"))
    _k1, _k2a, _k2b = jr.split(jr.key(2026), 3)
    _ord = euler_maruyama_order_study(_k1, n_paths=8192)

    _blocked = False
    try:
        jump_girsanov_guard(alpha=1.3, has_jumps=True)
    except ValueError:
        _blocked = True

    _p = sample_alpha_stable(_k2a, (128,), alpha=1.3, scale=0.5)
    _t = sample_alpha_stable(_k2b, (128,), alpha=1.3, scale=0.7)
    _loss_val = float(ecf_flom_loss(_p, _t))
    _grad = jax.grad(lambda x: ecf_flom_loss(x, _t))(_p)
    _grad_finite = bool(jnp.all(jnp.isfinite(_grad)))
    _grad_norm = float(jnp.linalg.norm(_grad))

    mo.md(
        "\n\n".join(
            [
                "#### Convergence & Heavy-Tail Safety Audit",
                (
                    "| Check | Measured Result | Reference / Expectation |\n"
                    "| :--- | :---: | :--- |\n"
                    f"| EM Strong Order ($L^2$) | `{_ord['strong_order']:.3f}` | Theory $0.500$ |\n"
                    f"| EM Weak Order (mean) | `{_ord['weak_order']:.3f}` | Theory $1.000$ |\n"
                    f"| `jump_girsanov_guard` ($\\alpha=1.3$) | `blocked={_blocked}` | Raises `ValueError` |\n"
                    f"| ECF/FLOM Loss ($\\alpha=1.3$) | `{_loss_val:.4e}` | Bounded & smooth |\n"
                    f"| Grad norm $\\lVert \\nabla_x L \\rVert_2$ | `{_grad_norm:.4e}` | `all_finite={_grad_finite}` |"
                ),
            ]
        )
    )
    return


@app.cell
def _(mo):
    step2_btn = mo.ui.run_button(label="Run Anomalous-Diffusion Architecture Ablation")
    mo.vstack([mo.md("### Step 2 — `NeuralSDE` vs. `LevyNeuralSDE` vs. `CaputoFNODE`"), step2_btn])
    return (step2_btn,)


@app.cell
def _(jr, mo, np, plt, run_anomalous_diffusion_ablation, step2_btn):
    mo.stop(not step2_btn.value, mo.md("*Click **Run Anomalous-Diffusion Architecture Ablation**.*"))
    _abl = run_anomalous_diffusion_ablation(jr.key(77), n_samples=96, n_steps=30)

    _fig, _axes = plt.subplots(1, 2, figsize=(10.4, 3.6), constrained_layout=True)
    _names = ["NeuralSDE\n(α=2)", "LevyNeuralSDE\n(α=1.45)", "CaputoFNODE\n(det., β=0.6)"]
    _losses = [_abl["loss_neural_sde"], _abl["loss_levy_sde"], _abl["loss_caputo_fnode"]]
    _colors = ["#2563eb", "#16a34a", "#dc2626"]
    _axes[0].bar(_names, _losses, color=_colors, alpha=0.82)
    _axes[0].set_title("Terminal ECF/FLOM Loss (lower is better)")
    _axes[0].set_ylabel("ECF + 0.25·FLOM² loss")
    _axes[0].grid(axis="y", alpha=0.3)

    _bins = np.linspace(-3.0, 3.5, 22)
    _axes[1].hist(np.clip(_abl["target_samples"], -3.0, 3.5), bins=_bins, density=True, alpha=0.45, color="#111827", label="Target (α=1.45)")
    _axes[1].hist(np.clip(_abl["levy_sde_samples"], -3.0, 3.5), bins=_bins, density=True, alpha=0.55, color="#16a34a", label="LevyNeuralSDE")
    _axes[1].hist(np.clip(_abl["neural_sde_samples"], -3.0, 3.5), bins=_bins, density=True, alpha=0.45, color="#2563eb", label="NeuralSDE")
    _axes[1].axvline(float(_abl["fnode_us"][-1]), color="#dc2626", ls="--", lw=1.8, label="CaputoFNODE u(1)")
    _axes[1].set_title("Clipped Terminal Samples at t=1")
    _axes[1].set_xlabel("State x(1)")
    _axes[1].set_ylabel("Density")
    _axes[1].legend(fontsize=8)
    _axes[1].grid(alpha=0.25)
    _plot = mo.as_html(_fig)
    plt.close(_fig)

    _note = mo.md(
        "\n\n".join(
            [
                "#### What Is Happening in This Figure?",
                (
                    f"1. **Left — ECF/FLOM ablation:** `NeuralSDE` = **`{_abl['loss_neural_sde']:.3e}`**, "
                    f"`LevyNeuralSDE` = **`{_abl['loss_levy_sde']:.3e}`**, deterministic `CaputoFNODE` = "
                    f"**`{_abl['loss_caputo_fnode']:.3e}`** (Girsanov guard active: `{_abl['girsanov_blocked']}`).\n"
                    "2. **Right — Distribution spread:** The deterministic `CaputoFNODE` outputs only a Dirac mass at $u(1)$, "
                    "so it captures temporal memory drift but misses heavy-tailed jump dispersion; matching marginal ECF "
                    "must also be paired with multi-time lag diagnostics to distinguish $\\beta < 1$ memory from $\\beta = 1$ jumps."
                ),
            ]
        )
    )
    mo.vstack([_plot, _note])
    return


@app.cell
def _(mo):
    mo.md("""
    ### Step 3 — Coding Lab Verification

    ```bash
    DPP_GRADE_STARTER=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v modules/M08-neural-sdes-levy-fnodes/tests/test_m08.py
    ```
    """)
    return


if __name__ == "__main__":
    app.run()
