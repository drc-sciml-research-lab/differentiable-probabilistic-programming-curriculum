"""Interactive Marimo workbook for M7: Fractional Calculus, Memory Kernels & Spectral Methods."""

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

    from dpp_core.fractional import (
        gl_fractional_deriv_direct,
        gl_fractional_deriv_fft,
        measure_caputo_l1_orders,
        mittag_leffler,
        rl_fractional_integral,
    )
    from dpp_core.prng import capture_runtime_metadata

    return (
        capture_runtime_metadata,
        gl_fractional_deriv_direct,
        gl_fractional_deriv_fft,
        jax,
        jnp,
        measure_caputo_l1_orders,
        mittag_leffler,
        mo,
        np,
        plt,
        rl_fractional_integral,
    )


@app.cell
def _(capture_runtime_metadata, mo):
    _meta = capture_runtime_metadata()
    mo.md(
        "\n\n".join(
            [
                "# M7 Interactive Lab — Fractional Calculus, GL FFT Custom VJP & Graded L1",
                (
                    f"**Runtime:** JAX `{_meta['jax_version']}` · backend `{_meta['default_backend']}` · "
                    f"`x64={_meta['x64_enabled']}`  \n"
                    "**Notation:** Fractional derivative order is strictly $\\beta \\in (0, 1]$ (distinct from Lévy $\\alpha$).  \n"
                    "**Pedagogy:** Step 0 M5 Memory Primer → Step 1 Mittag-Leffler & GL FFT VJP Gradcheck → "
                    "Step 2 Interactive Stynes Graded-L1 Explorer."
                ),
            ]
        )
    )
    return


@app.cell
def _(mo):
    _bypass = mo.accordion(
        {
            "Step 0 — M5 Stochastic Memory Primer & Stynes Graded-Mesh Drawer (Click to expand)": mo.md(
                r"""
                **M5 Primer (for SciML Track bypass):** Keep $H \in (0,1)$ (self-similarity), $\alpha \in (0,2]$
                (heavy-tail jump index), and $\beta \in (0,1]$ (fractional time-derivative order) distinct.
                While fBm integrates Gaussian white noise fractionally with order $H - 1/2$, Caputo relaxation
                ${}^C D_t^\beta u + \lambda u = 0$ decays algebraically as $E_{\beta,1}(-\lambda t^\beta) \sim t^{-\beta}$.

                **Grünwald-Letnikov Toeplitz-FFT:** Weights $w_0=1$, $w_k = w_{k-1}(1-(\beta+1)/k)$ decay as $O(k^{-\beta-1})$.
                Zero-padded FFT computes the causal derivative in $O(N\log N)$, and its custom VJP pulls back through
                reverse causal correlation $\bar{y} = \Delta t^{-\beta}\mathrm{rev}(w * \mathrm{rev}(g))$.
                """
            )
        }
    )
    _bypass
    return


@app.cell
def _(mo):
    step1_btn = mo.ui.run_button(label="Run Mittag-Leffler & GL FFT Custom-VJP Audit")
    mo.vstack([mo.md("### Step 1 — PRIMM: Exact Limits, $O(N\\log N)$ FFT Equivalence & VJP Gradcheck"), step1_btn])
    return (step1_btn,)


@app.cell
def _(
    gl_fractional_deriv_direct,
    gl_fractional_deriv_fft,
    jax,
    jnp,
    mittag_leffler,
    mo,
    np,
    rl_fractional_integral,
    step1_btn,
):
    mo.stop(not step1_btn.value, mo.md("*Click **Run Mittag-Leffler & GL FFT Custom-VJP Audit**.*"))
    _z = jnp.linspace(-2.0, 2.0, 9, dtype=jnp.float64)
    _err_exp = float(jnp.max(jnp.abs(mittag_leffler(_z, 1.0, 1.0) - jnp.exp(_z))))
    _zp = jnp.linspace(0.0, 2.0, 9, dtype=jnp.float64)
    _err_cosh = float(jnp.max(jnp.abs(mittag_leffler(_zp, 2.0, 1.0) - jnp.cosh(jnp.sqrt(_zp)))))

    _t = jnp.linspace(0.0, 1.0, 128, dtype=jnp.float64)
    _dt = float(_t[1] - _t[0])
    _y = jnp.sin(2.0 * np.pi * _t) + 0.5 * _t**2
    _beta = 0.65
    _d_dir = gl_fractional_deriv_direct(_y, _beta, _dt)
    _d_fft = gl_fractional_deriv_fft(_y, _beta, _dt)
    _fft_err = float(jnp.max(jnp.abs(_d_fft - _d_dir)))

    _loss = lambda yy, bb: jnp.sum(jnp.sin(gl_fractional_deriv_fft(yy, bb, _dt)))  # noqa: E731
    _gy, _gb = jax.grad(_loss, argnums=(0, 1))(_y, _beta)
    _eps = 1e-6
    _fd_b = float((_loss(_y, _beta + _eps) - _loss(_y, _beta - _eps)) / (2.0 * _eps))
    _vjp_b_err = abs(float(_gb) - _fd_b)

    _u = jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64)
    _v = jnp.zeros_like(_y).at[10].set(1.0)
    _fd_y10 = float((_loss(_y + _eps * _v, _beta) - _loss(_y - _eps * _v, _beta)) / (2.0 * _eps))
    _vjp_y_err = abs(float(_gy[10]) - _fd_y10)
    _ = _u

    _rl_int = rl_fractional_integral(jnp.ones_like(_t), 1.0, _dt)
    _rl_err = float(jnp.max(jnp.abs(_rl_int[-1] - (1.0 + _dt))))

    mo.md(
        "\n\n".join(
            [
                "#### Operator Equivalence & Custom-VJP Verification (`float64`)",
                (
                    "| Check | Measured Error | Reference / Notes |\n"
                    "| :--- | :---: | :--- |\n"
                    f"| $E_{{1,1}}(z)$ vs. $e^z$ | `{_err_exp:.2e}` | $z \\in [-2, 2]$ |\n"
                    f"| $E_{{2,1}}(z)$ vs. $\\cosh(\\sqrt{{z}})$ | `{_err_cosh:.2e}` | $z \\in [0, 2]$ |\n"
                    f"| GL FFT vs. Direct $O(N^2)$ | `{_fft_err:.2e}` | $N=128$, $\\beta=0.65$ |\n"
                    f"| Custom VJP $\\partial L / \\partial \\beta$ | `{_vjp_b_err:.2e}` | VJP `{float(_gb):.8f}` vs. FD `{_fd_b:.8f}` |\n"
                    f"| Custom VJP $\\partial L / \\partial y_{{10}}$ | `{_vjp_y_err:.2e}` | VJP `{float(_gy[10]):.8f}` vs. FD `{_fd_y10:.8f}` |\n"
                    f"| RL Integral $\\beta=1$ check | `{_rl_err:.2e}` | Left-Riemann endpoint $1 + \\Delta t$ |"
                ),
            ]
        )
    )
    return


@app.cell
def _(mo):
    beta_slider = mo.ui.slider(0.3, 0.8, step=0.1, value=0.5, label="Fractional order β ∈ (0, 1)")
    step2_btn = mo.ui.run_button(label="Run Stynes Graded Caputo L1 Explorer")
    mo.vstack([mo.md("### Step 2 — Initial Singularity & Optimal Graded-Mesh Caputo L1 Convergence"), beta_slider, step2_btn])
    return beta_slider, step2_btn


@app.cell
def _(beta_slider, jnp, measure_caputo_l1_orders, mittag_leffler, mo, np, plt, step2_btn):
    mo.stop(not step2_btn.value, mo.md("*Select fractional order β and click **Run Stynes Graded Caputo L1 Explorer**.*"))
    _beta = float(beta_slider.value)
    _ord = measure_caputo_l1_orders(beta=_beta, lam=1.0, ns=(32, 64, 128, 256))
    _ts = np.linspace(0.0, 2.0, 200)
    _ml = np.asarray(mittag_leffler(-jnp.asarray(_ts, dtype=jnp.float64) ** _beta, _beta, 1.0))
    _exp = np.exp(-_ts)

    _fig, _axes = plt.subplots(1, 2, figsize=(10.2, 3.6), constrained_layout=True)
    _axes[0].plot(_ts, _ml, color="#2563eb", lw=2.0, label=f"E_{{{_beta:.1f},1}}(-t^{_beta:.1f})")
    _axes[0].plot(_ts, _exp, "k--", lw=1.5, label="exp(-t) (β=1)")
    _axes[0].set_title("Mittag-Leffler vs. Exponential Relaxation")
    _axes[0].set_xlabel("t")
    _axes[0].set_ylabel("u(t)")
    _axes[0].legend(fontsize=8)
    _axes[0].grid(alpha=0.3)

    _ns = _ord["ns"]
    _axes[1].loglog(_ns, _ord["errors_uniform"], "o-", color="#dc2626", label=f"Uniform r=1 (slope={_ord['order_uniform']:.2f})")
    _axes[1].loglog(_ns, _ord["errors_graded"], "s-", color="#16a34a", label=f"Graded r={_ord['r_opt']:.2f} (slope={_ord['order_graded']:.2f})")
    _axes[1].set_title(f"Caputo L1 Max-Norm Error (β={_beta:.1f})")
    _axes[1].set_xlabel("Grid intervals N")
    _axes[1].set_ylabel("Max error on [0, 1]")
    _axes[1].legend(fontsize=8)
    _axes[1].grid(alpha=0.3, which="both")
    _plot = mo.as_html(_fig)
    plt.close(_fig)

    _note = mo.md(
        "\n\n".join(
            [
                "#### What Is Happening in This Figure?",
                (
                    f"1. **Left — Non-local memory:** For $\\beta = {_beta:.1f} < 1$, Mittag-Leffler decay starts steeper "
                    "near $t=0$ ($t^\\beta$ cusp) and then crosses above $e^{-t}$ into a slow algebraic tail $t^{-\\beta}$.\n"
                    f"2. **Right — Stynes graded-mesh recovery:** On $u(t)=t^{{\\beta}}+t^2$, uniform L1 ($r=1$) attains slope "
                    f"**`{_ord['order_uniform']:.2f}`** (theory $\\beta={_beta:.2f}$), while optimal grading "
                    f"$r = (2-\\beta)/\\beta = {_ord['r_opt']:.2f}$ restores slope **`{_ord['order_graded']:.2f}`** "
                    f"(theory $2-\\beta={2.0-_beta:.2f}$)."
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
    DPP_GRADE_STARTER=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v modules/M07-fractional-calculus-spectral/tests/test_m07.py
    ```
    """)
    return


if __name__ == "__main__":
    app.run()
