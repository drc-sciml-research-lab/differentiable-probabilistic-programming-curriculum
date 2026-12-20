"""Interactive Marimo workbook for M4: Numerical Analysis, Stiff Solvers & Differentiable ODEs."""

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

    from dpp_core.prng import capture_runtime_metadata
    from dpp_core.stiff_odes import (
        compare_diffrax_adjoints,
        compare_explicit_vs_implicit_stiff,
        measure_solver_convergence_order,
    )

    return (
        capture_runtime_metadata,
        compare_diffrax_adjoints,
        compare_explicit_vs_implicit_stiff,
        measure_solver_convergence_order,
        mo,
        np,
        plt,
    )


@app.cell
def _(capture_runtime_metadata, mo):
    _meta = capture_runtime_metadata()
    mo.md(
        "\n\n".join(
            [
                "# M4 Interactive Lab — Stiff ODEs, L-Stability & Diffrax Adjoints",
                (
                    f"**Runtime:** JAX `{_meta['jax_version']}` · backend `{_meta['default_backend']}` · "
                    f"`x64={_meta['x64_enabled']}`  \n"
                    "**Pedagogy:** Step 0 A-/L-Stability Drawer → Step 1 PRIMM Adjoint Gradient Bias → "
                    "Step 2 Interactive Stiffness & Convergence-Order Explorer."
                ),
            ]
        )
    )
    return


@app.cell
def _(mo):
    _bypass = mo.accordion(
        {
            "Step 0 — Expertise-Reversal Bypass & Stiff Adjoint Theory Drawer (Click to expand)": mo.md(
                r"""
                On Dahlquist $y' = \lambda y$ ($\lambda < 0$), explicit Euler requires $\Delta t \le 2/|\lambda|$.
                L-stable implicit solvers (`diffrax.Kvaerno3`) satisfy $|R(z)| \le 1$ on $\operatorname{Re}(z) \le 0$ and $\lim_{\operatorname{Re}(z)\to-\infty} R(z) = 0$.

                For gradients, `RecursiveCheckpointAdjoint` differentiates the discrete forward solve in $O(\log N)$ memory,
                whereas `BacksolveAdjoint` integrates stiff modes backward in time as $e^{+|\lambda|(t_1 - t)}$.
                """
            )
        }
    )
    _bypass
    return


@app.cell
def _(mo):
    adj_btn = mo.ui.run_button(label="Run Diffrax Adjoint Bias Comparison")
    mo.vstack([mo.md("### Step 1 — PRIMM: `RecursiveCheckpointAdjoint` vs. `BacksolveAdjoint` vs. `ImplicitAdjoint`"), adj_btn])
    return (adj_btn,)


@app.cell
def _(adj_btn, compare_diffrax_adjoints, mo):
    mo.stop(not adj_btn.value, mo.md("*Click **Run Diffrax Adjoint Bias Comparison**.*"))
    _res = compare_diffrax_adjoints(theta=1.2, stiffness=30.0, t1=1.0)
    mo.md(
        "\n\n".join(
            [
                "#### Adjoint Gradient Audit (Stiffness $\\lambda = 30$)",
                (
                    "| Adjoint Method | Computed Gradient | Exact Analytic | Absolute Bias |\n"
                    "| :--- | :---: | :---: | :---: |\n"
                    f"| **`RecursiveCheckpointAdjoint`** | `{_res['grad_recursive']:.8f}` | `{_res['grad_exact']:.8f}` | `{_res['bias_recursive']:.2e}` |\n"
                    f"| **`BacksolveAdjoint`** | `{_res['grad_backsolve']:.8f}` | `{_res['grad_exact']:.8f}` | `{_res['bias_backsolve']:.2e}` |\n"
                    f"| **`ImplicitAdjoint` (steady state)** | `{_res['grad_implicit']:.8f}` | `{_res['grad_implicit_exact']:.8f}` | `{_res['bias_implicit']:.2e}` |"
                ),
                (
                    "At moderate stiffness ($\\lambda = 30$) with tight `float64` `PIDController` tolerances, both "
                    "`RecursiveCheckpointAdjoint` and `BacksolveAdjoint` stay near `1e-8`; severe `BacksolveAdjoint` "
                    "bias emerges at higher stiffness ($\\lambda \\gg 100$) or looser/`float32` tolerances where backward "
                    "integration amplifies stiff modes as $e^{+\\lambda(t_1 - t)}$. `ImplicitAdjoint` differentiates the steady-state root to machine precision."
                ),
            ]
        )
    )
    return


@app.cell
def _(mo):
    stiff_slider = mo.ui.slider(40.0, 200.0, step=20.0, value=100.0, label="Stiffness λ (Prothero-Robinson)")
    conv_btn = mo.ui.run_button(label="Run Stiff Stability & Convergence-Order Explorer")
    mo.vstack([mo.md("### Step 2 — Interactive Stiffness & Global Order Verification"), stiff_slider, conv_btn])
    return conv_btn, stiff_slider


@app.cell
def _(
    compare_explicit_vs_implicit_stiff,
    conv_btn,
    measure_solver_convergence_order,
    mo,
    plt,
    stiff_slider,
):
    mo.stop(not conv_btn.value, mo.md("*Choose stiffness λ and click **Run Stiff Stability & Convergence-Order Explorer**.*"))
    _lam = float(stiff_slider.value)
    _st = compare_explicit_vs_implicit_stiff(stiffness=_lam, dt=0.05, t1=1.0)
    _ord_e = measure_solver_convergence_order("euler")
    _ord_h = measure_solver_convergence_order("heun")
    _ord_k = measure_solver_convergence_order("kvaerno3")

    _fig, _axes = plt.subplots(1, 2, figsize=(10.2, 3.6), constrained_layout=True)
    _axes[0].plot(_st["ts"], _st["exact"], "k-", lw=2.0, label="Exact cos(t)")
    _axes[0].plot(_st["ts"], _st["y_kvaerno3"], "o--", ms=3, color="#16a34a", label=f"Kvaerno3 (err={_st['max_err_kvaerno3']:.2e})")
    _axes[0].set_title(f"Prothero-Robinson (λ={_lam:.0f}, dt=0.05; Euler err={_st['max_err_euler']:.2e})")
    _axes[0].set_xlabel("t")
    _axes[0].set_ylabel("y(t)")
    _axes[0].legend(fontsize=8)
    _axes[0].grid(alpha=0.3)

    for _res, _lbl in ((_ord_e, "Euler"), (_ord_h, "Heun"), (_ord_k, "Kvaerno3")):
        _axes[1].loglog(_res["dts"], _res["errors"], "o-", label=f"{_lbl} (slope={_res['order']:.2f})")
    _axes[1].set_title("Global Convergence Order (float64)")
    _axes[1].set_xlabel("Step size dt")
    _axes[1].set_ylabel("Global error at t=1")
    _axes[1].legend(fontsize=8)
    _axes[1].grid(alpha=0.3, which="both")
    _plot = mo.as_html(_fig)
    plt.close(_fig)

    _note = mo.md(
        "\n\n".join(
            [
                "#### What Is Happening in This Graph?",
                (
                    f"1. **Left — Stiff stability:** Explicit Euler's stability limit is $\\Delta t \\le 2/\\lambda = {_st['euler_stability_limit']:.4f} < 0.05$, "
                    f"so Euler blows up to **`{_st['max_err_euler']:.2e}`**, whereas L-stable `Kvaerno3` tracks $\\cos(t)$ to **`{_st['max_err_kvaerno3']:.2e}`**.\n"
                    f"2. **Right — Empirical orders:** Log-log slopes measure `Euler` = **`{_ord_e['order']:.2f}`** (1), "
                    f"`Heun` = **`{_ord_h['order']:.2f}`** (2), and `Kvaerno3` = **`{_ord_k['order']:.2f}`** (3)."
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
    DPP_GRADE_STARTER=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v modules/M04-numerical-stiff-neural-odes/tests/test_m04.py
    ```
    """)
    return


if __name__ == "__main__":
    app.run()
