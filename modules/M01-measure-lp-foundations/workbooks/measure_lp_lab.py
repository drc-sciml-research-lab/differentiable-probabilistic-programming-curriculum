"""Interactive Marimo workbook for M1: Measure, Integration & L^p Foundations.

Pure-JAX float64 characteristic-function inversion (Gil-Pelaez & centered FFT)
and Tonelli/layer-cake moment-boundary explorer.
"""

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

    from dpp_core.measure_lp import (
        estimate_ccdf_tail_slope,
        estimate_hill_tail_exponent,
        fft_cf_invert_pdf,
        gil_pelaez_cdf,
        gil_pelaez_pdf,
        layer_cake_moment_curve,
        stable_characteristic_function,
    )
    from dpp_core.prng import capture_runtime_metadata, make_key
    from dpp_core.processes import sample_alpha_stable

    return (
        capture_runtime_metadata,
        estimate_ccdf_tail_slope,
        estimate_hill_tail_exponent,
        fft_cf_invert_pdf,
        gil_pelaez_cdf,
        gil_pelaez_pdf,
        jax,
        jnp,
        layer_cake_moment_curve,
        make_key,
        mo,
        np,
        plt,
        sample_alpha_stable,
        stable_characteristic_function,
    )


@app.cell
def _(capture_runtime_metadata, mo):
    _meta = capture_runtime_metadata()
    mo.md(
        "\n\n".join(
            [
                "# M1 Interactive Lab — Measure, $L^p$ & Characteristic-Function Inversion",
                (
                    f"**Runtime:** JAX `{_meta['jax_version']}` · backend `{_meta['default_backend']}` · "
                    f"`x64={_meta['x64_enabled']}`  \n"
                    "**Pedagogy:** Step 0 Theory Bypass → Step 1 PRIMM Cauchy vs. Gaussian Inversion → "
                    "Step 2 Interactive $(\\alpha, \\beta, p)$ Moment-Boundary & Tail Explorer."
                ),
            ]
        )
    )
    return


@app.cell
def _(mo):
    _bypass = mo.accordion(
        {
            "Step 0 — Expertise-Reversal Bypass & Layer-Cake Theory Drawer (Click to expand)": mo.md(
                r"""
                If you can already prove why $\mathbb{E}[|X|^p] < \infty \iff p < \alpha$ using
                **Tonelli's theorem** and derive the centered FFT sign factor $(-1)^{j+k}$, skip directly to **Step 2**.

                $$\mathbb{E}[|X|^p] = p \int_0^\infty t^{p-1}\mathbb{P}(|X| > t)\,dt, \qquad \mathbb{P}(|X| > t) \sim C_\alpha t^{-\alpha} \implies t^{p - 1 - \alpha} \in L^1([t_0,\infty)) \iff p < \alpha.$$

                For Nolan's $S^0$ convention, $\alpha = 2, \gamma = 1$ gives $\varphi(t) = e^{-t^2}$, i.e. $\mathcal{N}(0, 2)$ ($\sigma^2 = 2\gamma^2$).
                """
            )
        }
    )
    _bypass
    return


@app.cell
def _(mo):
    cf_pred = mo.ui.dropdown(
        options={
            "Select a prediction...": "none",
            "f(0) = 1/pi ≈ 0.3183 (Cauchy) and 1/(2 sqrt(pi)) ≈ 0.2821 (Gaussian N(0,2))": "nolan_s0",
            "f(0) = 1/pi ≈ 0.3183 (Cauchy) and 1/sqrt(2 pi) ≈ 0.3989 (N(0,1))": "unit_var",
            "Both diverge at x = 0 because alpha < 2": "diverge",
        },
        value="Select a prediction...",
        label="Step 1 — PRIMM Predict: With scale γ = 1 in Nolan S^0, what are the peak densities f(0) for α = 1 and α = 2?",
    )
    invert_btn = mo.ui.run_button(label="Run Cauchy vs. Gaussian CF Inversion")
    mo.vstack([cf_pred, invert_btn])
    return cf_pred, invert_btn


@app.cell
def _(
    cf_pred,
    fft_cf_invert_pdf,
    gil_pelaez_cdf,
    gil_pelaez_pdf,
    invert_btn,
    jax,
    jnp,
    mo,
    np,
    plt,
):
    mo.stop(
        not invert_btn.value,
        mo.md("*Select a prediction above, then click **Run Cauchy vs. Gaussian CF Inversion**.*"),
    )
    _x = jnp.linspace(-8.0, 8.0, 321, dtype=jnp.float64)
    _cauchy_exact_pdf = 1.0 / (np.pi * (1.0 + _x**2))
    _cauchy_exact_cdf = 0.5 + jnp.arctan(_x) / np.pi
    _gauss_exact_pdf = jnp.exp(-0.25 * _x**2) / (2.0 * np.sqrt(np.pi))
    _gauss_exact_cdf = 0.5 * (1.0 + jax.scipy.special.erf(_x / 2.0))

    _c_pdf = gil_pelaez_pdf(_x, alpha=1.0, beta=0.0, scale=1.0)
    _c_cdf = gil_pelaez_cdf(_x, alpha=1.0, beta=0.0, scale=1.0)
    _g_pdf = gil_pelaez_pdf(_x, alpha=2.0, beta=0.0, scale=1.0)
    _g_cdf = gil_pelaez_cdf(_x, alpha=2.0, beta=0.0, scale=1.0)

    _xg_c, _fft_c = fft_cf_invert_pdf(alpha=1.0, beta=0.0, scale=1.0, n_grid=4096, dx=0.05)
    _xg_g, _fft_g = fft_cf_invert_pdf(alpha=2.0, beta=0.0, scale=1.0, n_grid=4096, dx=0.05)
    jax.block_until_ready((_c_pdf, _c_cdf, _g_pdf, _g_cdf, _fft_c, _fft_g))

    _mask = (np.asarray(_xg_c) >= -8.0) & (np.asarray(_xg_c) <= 8.0)
    _fft_c_err = float(
        np.max(np.abs(np.asarray(_fft_c)[_mask] - 1.0 / (np.pi * (1.0 + np.asarray(_xg_c)[_mask] ** 2))))
    )
    _fft_g_err = float(
        np.max(
            np.abs(np.asarray(_fft_g)[_mask] - np.exp(-0.25 * np.asarray(_xg_g)[_mask] ** 2) / (2.0 * np.sqrt(np.pi)))
        )
    )
    _gp_c_pdf_err = float(jnp.max(jnp.abs(_c_pdf - _cauchy_exact_pdf)))
    _gp_c_cdf_err = float(jnp.max(jnp.abs(_c_cdf - _cauchy_exact_cdf)))
    _gp_g_pdf_err = float(jnp.max(jnp.abs(_g_pdf - _gauss_exact_pdf)))
    _gp_g_cdf_err = float(jnp.max(jnp.abs(_g_cdf - _gauss_exact_cdf)))

    _fig, _axes = plt.subplots(1, 2, figsize=(10.2, 3.6))
    _axes[0].plot(np.asarray(_x), np.asarray(_cauchy_exact_pdf), "k-", lw=1.8, label="Exact Cauchy(0,1)")
    _axes[0].plot(np.asarray(_x), np.asarray(_c_pdf), "--", color="#dc2626", lw=1.4, label="Gil-Pelaez PDF")
    _axes[0].plot(np.asarray(_x), np.asarray(_gauss_exact_pdf), color="#1d4ed8", lw=1.8, label="Exact N(0,2)")
    _axes[0].plot(np.asarray(_x), np.asarray(_g_pdf), ":", color="#16a34a", lw=2.0, label="Gil-Pelaez N(0,2)")
    _axes[0].set_title("CF Inversion: Cauchy (α=1) vs. Gaussian (α=2)")
    _axes[0].set_xlabel("x")
    _axes[0].set_ylabel("Density f(x)")
    _axes[0].legend(fontsize=8)
    _axes[0].grid(alpha=0.3)

    _axes[1].semilogy(
        np.asarray(_x), np.maximum(np.abs(np.asarray(_c_pdf - _cauchy_exact_pdf)), 1e-16), label="Cauchy PDF err"
    )
    _axes[1].semilogy(
        np.asarray(_x), np.maximum(np.abs(np.asarray(_g_pdf - _gauss_exact_pdf)), 1e-16), label="Gaussian PDF err"
    )
    _axes[1].set_title("Pointwise Absolute Error (float64)")
    _axes[1].set_xlabel("x")
    _axes[1].set_ylabel("|f_hat(x) - f(x)|")
    _axes[1].legend(fontsize=8)
    _axes[1].grid(alpha=0.3, which="both")
    _fig.tight_layout()
    _plot = mo.as_html(_fig)
    plt.close(_fig)

    _verdict = (
        "**Prediction matched!** Under Nolan $S^0$ with $\\gamma = 1$, $\\alpha = 2$ has variance $2\\gamma^2 = 2$, so $f(0) = 1/(2\\sqrt{\\pi}) \\approx 0.2821$."
        if cf_pred.value == "nolan_s0"
        else "**Key convention catch:** Nolan $S^0$ sets $\\varphi(t) = e^{-\\gamma^2 t^2}$ at $\\alpha = 2$, so $\\gamma = 1$ gives $\\mathcal{N}(0, 2)$ ($f(0) \\approx 0.2821$), not $\\mathcal{N}(0, 1)$."
    )
    _summary = mo.md(
        "\n\n".join(
            [
                "#### What Is Happening in This Graph?",
                _verdict,
                (
                    "| Law | Gil-Pelaez PDF Max Err | Gil-Pelaez CDF Max Err | Centered FFT PDF Max Err |\n"
                    "| :--- | :---: | :---: | :---: |\n"
                    f"| **Cauchy ($\\alpha=1, \\gamma=1$)** | `{_gp_c_pdf_err:.2e}` | `{_gp_c_cdf_err:.2e}` | `{_fft_c_err:.2e}` |\n"
                    f"| **Gaussian ($\\alpha=2, \\gamma=1 \\Rightarrow \\mathcal{{N}}(0,2)$)** | `{_gp_g_pdf_err:.2e}` | `{_gp_g_cdf_err:.2e}` | `{_fft_g_err:.2e}` |"
                ),
                (
                    "1. **Left:** Both Cauchy and Gaussian densities match their closed-form curves visually across `[-8, 8]`, "
                    "even though Cauchy lacks both a finite mean and variance.\n"
                    "2. **Right:** Panel Gauss–Legendre quadrature in `float64` avoids the $t = 0$ singularity and reaches machine precision (`~1e-16`) "
                    "across the entire domain — far exceeding the `1e-6` mastery gate."
                ),
            ]
        )
    )
    mo.vstack([_plot, _summary])
    return


@app.cell
def _(mo):
    alpha_slider = mo.ui.slider(0.7, 2.0, step=0.1, value=1.3, label="Stability index α (Nolan S^0)")
    beta_slider = mo.ui.slider(-0.8, 0.8, step=0.2, value=0.4, label="Skewness β")
    p_slider = mo.ui.slider(0.4, 2.5, step=0.1, value=1.8, label="Moment exponent p")
    explore_btn = mo.ui.run_button(label="Run Layer-Cake Moment & Tail Explorer")
    mo.vstack(
        [
            mo.md("### Step 2 — Interactive $(\\alpha, \\beta, p)$ Moment-Boundary & Tail Explorer"),
            alpha_slider,
            beta_slider,
            p_slider,
            explore_btn,
        ]
    )
    return alpha_slider, beta_slider, explore_btn, p_slider


@app.cell
def _(
    alpha_slider,
    beta_slider,
    estimate_ccdf_tail_slope,
    estimate_hill_tail_exponent,
    explore_btn,
    gil_pelaez_pdf,
    jax,
    jnp,
    layer_cake_moment_curve,
    make_key,
    mo,
    np,
    p_slider,
    plt,
    sample_alpha_stable,
    stable_characteristic_function,
):
    mo.stop(
        not explore_btn.value,
        mo.md("*Choose $(\\alpha, \\beta, p)$ and click **Run Layer-Cake Moment & Tail Explorer**.*"),
    )
    _alpha = float(alpha_slider.value)
    _beta = float(beta_slider.value)
    _p_sel = float(p_slider.value)
    _sizes = (256, 1024, 4096, 16384)

    _samples = sample_alpha_stable(make_key(42), (16384,), alpha=_alpha, beta=_beta, scale=1.0)
    _p_vals = jnp.asarray([0.5, _p_sel, 2.0], dtype=jnp.float64)
    _moments = layer_cake_moment_curve(_samples, _p_vals, sample_sizes=_sizes)
    _ccdf = estimate_ccdf_tail_slope(_samples, q_low=0.93, q_high=0.995)
    _hill = estimate_hill_tail_exponent(_samples, k_fraction=0.03)

    _xg = jnp.linspace(-6.0, 6.0, 241, dtype=jnp.float64)
    _pdf = gil_pelaez_pdf(_xg, alpha=_alpha, beta=_beta, scale=1.0, t_max=50.0, n_quad=2048)
    _grad_alpha = jax.grad(
        lambda a: jnp.real(stable_characteristic_function(jnp.asarray(1.2, dtype=jnp.float64), a, _beta))
    )(jnp.asarray(_alpha, dtype=jnp.float64))
    jax.block_until_ready((_moments, _ccdf["alpha_hat"], _hill, _pdf, _grad_alpha))

    _fig, _axes = plt.subplots(1, 3, figsize=(12.2, 3.5))
    _axes[0].plot(np.asarray(_xg), np.asarray(_pdf), color="#2563eb", lw=1.8)
    _axes[0].set_title(f"Nolan S^0 PDF (α={_alpha:.1f}, β={_beta:.1f})")
    _axes[0].set_xlabel("x")
    _axes[0].set_ylabel("f(x)")
    _axes[0].grid(alpha=0.3)

    _m_np = np.asarray(_moments)
    for _i, _lbl in enumerate((f"p=0.5 ({'<' if 0.5 < _alpha else '>='}α)", f"p={_p_sel:.1f}", "p=2.0")):
        _axes[1].loglog(_sizes, np.maximum(_m_np[_i], 1e-12), "o-", label=_lbl)
    _axes[1].set_title("Empirical E[|X|^p] vs. Sample Size N")
    _axes[1].set_xlabel("Prefix sample size N")
    _axes[1].set_ylabel("Sample p-th moment")
    _axes[1].legend(fontsize=8)
    _axes[1].grid(alpha=0.3, which="both")

    _ts = np.asarray(_ccdf["ts"])
    _pv = np.asarray(_ccdf["ccdf"])
    _axes[2].loglog(_ts, _pv, "s", ms=4, color="#dc2626", label="Empirical CCDF")
    _fit_y = _pv[0] * (_ts / _ts[0]) ** (-float(_ccdf["alpha_hat"]))
    _axes[2].loglog(_ts, _fit_y, "k--", label=f"Slope -α̂ = {-float(_ccdf['alpha_hat']):.2f}")
    _axes[2].set_title("Log-Log Tail CCDF Regression")
    _axes[2].set_xlabel("Threshold t")
    _axes[2].set_ylabel("P(|X| > t)")
    _axes[2].legend(fontsize=8)
    _axes[2].grid(alpha=0.3, which="both")
    _fig.tight_layout()
    _plot2 = mo.as_html(_fig)
    plt.close(_fig)

    _regime = (
        f"Because $p = {_p_sel:.1f} < \\alpha = {_alpha:.1f}$, $\\mathbb{{E}}[|X|^p]$ is **finite** and stabilizes as $N$ grows."
        if _p_sel < _alpha
        else (
            f"Because $p = {_p_sel:.1f} \\ge \\alpha = {_alpha:.1f}$ (and $\\alpha < 2$), $\\mathbb{{E}}[|X|^p] = +\\infty$ — "
            "notice the sample moment stays finite numerically yet drifts upward / jumps via extreme draws."
            if _alpha < 2.0
            else "At $\\alpha = 2.0$ (Gaussian), **all** finite moments $p > 0$ exist and stabilize cleanly."
        )
    )
    _note = mo.md(
        "\n\n".join(
            [
                "#### What Is Happening in This Graph?",
                _regime,
                (
                    f"- **Tail estimates:** CCDF log-log $\\hat{{\\alpha}} = {float(_ccdf['alpha_hat']):.2f}$, "
                    f"Hill $\\hat{{\\alpha}}_{{\\text{{Hill}}}} = {float(_hill):.2f}$ (true $\\alpha = {_alpha:.1f}$).\n"
                    f"- **AD sanity at $\\alpha = {_alpha:.1f}$:** $\\partial_\\alpha \\operatorname{{Re}}[\\varphi(1.2)] = {float(_grad_alpha):+.5f}$ (finite even at $\\alpha = 1.0$)."
                ),
            ]
        )
    )
    mo.vstack([_plot2, _note])
    return


@app.cell
def _(mo):
    mo.md("""
    ### Step 3 — Coding Lab Verification

    Implement the stubbed functions in `labs/starter/lab_stub.py`, then verify:
    ```bash
    DPP_GRADE_STARTER=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v modules/M01-measure-lp-foundations/tests/test_m01.py
    ```
    """)
    return


if __name__ == "__main__":
    app.run()
