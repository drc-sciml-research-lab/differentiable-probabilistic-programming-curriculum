"""Interactive Marimo workbook for M3: Functional Analysis, Operators & Regularity Spaces."""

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

    from dpp_core.prng import capture_runtime_metadata
    from dpp_core.regularity import (
        besov_wavelet_norm,
        dwt_periodic_decompose,
        estimate_besov_regularity_exponent,
        gagliardo_seminorm,
        quasi_triangle_constant,
        weierstrass_signal,
    )

    return (
        besov_wavelet_norm,
        capture_runtime_metadata,
        dwt_periodic_decompose,
        estimate_besov_regularity_exponent,
        gagliardo_seminorm,
        jax,
        jnp,
        mo,
        np,
        plt,
        quasi_triangle_constant,
        weierstrass_signal,
    )


@app.cell
def _(capture_runtime_metadata, mo):
    _meta = capture_runtime_metadata()
    mo.md(
        "\n\n".join(
            [
                "# M3 Interactive Lab — Quasi-Banach Geometry, Besov Wavelets & Gagliardo Seminorms",
                (
                    f"**Runtime:** JAX `{_meta['jax_version']}` · backend `{_meta['default_backend']}` · "
                    f"`x64={_meta['x64_enabled']}`  \n"
                    "**Pedagogy:** Step 0 Theory Drawer → Step 1 PRIMM Parseval & Sparse-Jump Contrast → "
                    "Step 2 Interactive Weierstrass & Non-Convex $\\ell^p$ Explorer."
                ),
            ]
        )
    )
    return


@app.cell
def _(mo):
    _bypass = mo.accordion(
        {
            "Step 0 — Expertise-Reversal Bypass & Besov Equivalence Drawer (Click to expand)": mo.md(
                r"""
                If you can already prove why $s^*(p) = \gamma$ for Weierstrass $W_\gamma$ and
                $s^*(p) = 1/p$ for an isolated jump in $B^s_{p,q}$, skip directly to **Step 2**.

                $$\|f\|_{B^s_{p,q}} \asymp \|c_{m_0}\|_{\ell^p} + \left(\sum_{m=m_0}^{J-1} \left[2^{m(s + 1/2 - 1/p)} \|d_m\|_{\ell^p}\right]^q\right)^{1/q}, \qquad K_p = \max\!\left(1,\, 2^{1/p - 1}\right).$$
                """
            )
        }
    )
    _bypass
    return


@app.cell
def _(mo):
    jump_pred = mo.ui.dropdown(
        options={
            "Select a prediction...": "none",
            "s*(p) = 1/p (0.5 at p=2, 1.0 at p=1, 2.0 at p=0.5)": "inv_p",
            "s*(p) = 0.5 for every p > 0": "const_half",
            "s*(p) = 0 for every p > 0": "zero",
        },
        value="Select a prediction...",
        label="Step 1 — PRIMM Predict: For a boxcar jump f(t) = 1_{[1/4, 3/4)}(t), what does Besov slope s*(p) equal?",
    )
    parseval_btn = mo.ui.run_button(label="Run Parseval & Jump Regularity Check")
    mo.vstack([jump_pred, parseval_btn])
    return jump_pred, parseval_btn


@app.cell
def _(
    dwt_periodic_decompose,
    estimate_besov_regularity_exponent,
    jax,
    jnp,
    jump_pred,
    mo,
    np,
    parseval_btn,
    plt,
):
    mo.stop(
        not parseval_btn.value,
        mo.md("*Select a prediction above, then click **Run Parseval & Jump Regularity Check**.*"),
    )
    _n = 2048
    _t = jnp.arange(_n, dtype=jnp.float64) / float(_n)
    _jump = jnp.where((_t >= 0.25) & (_t < 0.75), 1.0, 0.0)
    _e_in = float(jnp.sum(_jump * _jump))

    _c_h, _d_h = dwt_periodic_decompose(_jump, wavelet="haar", max_level=6)
    _c_d, _d_d = dwt_periodic_decompose(_jump, wavelet="db3", max_level=6)
    _e_h = float(jnp.sum(_c_h * _c_h) + sum(jnp.sum(d * d) for d in _d_h))
    _e_d = float(jnp.sum(_c_d * _c_d) + sum(jnp.sum(d * d) for d in _d_d))
    _err_h = abs(_e_h - _e_in) / _e_in
    _err_d = abs(_e_d - _e_in) / _e_in

    _ps = np.array([0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
    _s_emp = np.array(
        [float(estimate_besov_regularity_exponent(_jump, p, wavelet="db3", min_level=1, max_level=6)) for p in _ps]
    )
    jax.block_until_ready((_c_h, _c_d))

    _fig, _axes = plt.subplots(1, 2, figsize=(10.0, 3.5))
    _axes[0].plot(np.asarray(_t), np.asarray(_jump), color="#0f172a", lw=1.8, label="Boxcar jump")
    _axes[0].set_title("Piecewise-Smooth Jump Signal")
    _axes[0].set_xlabel("t")
    _axes[0].set_ylabel("f(t)")
    _axes[0].grid(alpha=0.3)

    _axes[1].plot(_ps, 1.0 / _ps, "k--", lw=1.8, label="Theory s*(p) = 1/p")
    _axes[1].plot(_ps, _s_emp, "o-", color="#2563eb", lw=1.8, label="Empirical Besov slope")
    _axes[1].set_title("Sparse Jump Smoothness Across p")
    _axes[1].set_xlabel("Integrability exponent p")
    _axes[1].set_ylabel("Besov smoothness s*(p)")
    _axes[1].legend(fontsize=8)
    _axes[1].grid(alpha=0.3)
    _fig.tight_layout()
    _plot = mo.as_html(_fig)
    plt.close(_fig)

    _verdict = (
        "**Prediction matched!** Wavelet sparsity boosts jump regularity to $s^*(p) = 1/p$."
        if jump_pred.value == "inv_p"
        else "**Key functional-analytic insight:** Jumps look rough in $L^2$ ($s^*(2)=0.5$) yet smooth in quasi-Banach $p < 1$ ($s^*(0.5)=2.0$)."
    )
    _summary = mo.md(
        "\n\n".join(
            [
                "#### What Is Happening in This Graph?",
                _verdict,
                (
                    "| Wavelet | Input Energy | Transformed Energy | Relative Parseval Error |\n"
                    "| :--- | :---: | :---: | :---: |\n"
                    f"| **Haar (L=2)** | `{_e_in:.1f}` | `{_e_h:.12f}` | `{_err_h:.2e}` |\n"
                    f"| **Daubechies-3 (L=6)** | `{_e_in:.1f}` | `{_e_d:.12f}` | `{_err_d:.2e}` |"
                ),
                (
                    "1. **Left:** Two isolated discontinuities separated by flat constant regions.\n"
                    "2. **Right:** Only $O(1)$ wavelets straddle each jump at scale $m$, so decreasing $p$ suppresses the jump penalty "
                    "and lifts the empirical curve right onto the theoretical $1/p$ hyperbola."
                ),
            ]
        )
    )
    mo.vstack([_plot, _summary])
    return


@app.cell
def _(mo):
    gamma_slider = mo.ui.slider(0.25, 0.85, step=0.1, value=0.55, label="Weierstrass Hölder γ")
    p_slider = mo.ui.slider(0.4, 2.5, step=0.1, value=0.6, label="Exponent p (quasi-Banach if < 1)")
    weier_btn = mo.ui.run_button(label="Run Weierstrass & Unit-Ball Explorer")
    mo.vstack(
        [
            mo.md("### Step 2 — Interactive Weierstrass Slope, Gagliardo & $\\ell^p$ Unit Ball"),
            gamma_slider,
            p_slider,
            weier_btn,
        ]
    )
    return gamma_slider, p_slider, weier_btn


@app.cell
def _(
    besov_wavelet_norm,
    estimate_besov_regularity_exponent,
    gagliardo_seminorm,
    gamma_slider,
    jax,
    mo,
    np,
    p_slider,
    plt,
    quasi_triangle_constant,
    weier_btn,
    weierstrass_signal,
):
    mo.stop(
        not weier_btn.value,
        mo.md("*Choose $(\\gamma, p)$ and click **Run Weierstrass & Unit-Ball Explorer**.*"),
    )
    _gamma = float(gamma_slider.value)
    _p = float(p_slider.value)
    _n = 2048
    _w = weierstrass_signal(_n, _gamma, n_terms=18)
    _s_hat = estimate_besov_regularity_exponent(_w, _p, wavelet="db3", min_level=2, max_level=6)
    _b_norm = besov_wavelet_norm(_w, s=min(_gamma - 0.1, 0.7), p=_p, q=2.0, wavelet="db3", max_level=6)
    _gag = gagliardo_seminorm(_w, s=max(0.1, _gamma - 0.1), p=_p, max_lag=48)
    _kp = quasi_triangle_constant(_p)
    jax.block_until_ready((_s_hat, _b_norm, _gag, _kp))

    _theta = np.linspace(0.0, 2.0 * np.pi, 400)
    _cx = np.cos(_theta)
    _cy = np.sin(_theta)
    _r_p = np.power(np.abs(_cx) ** _p + np.abs(_cy) ** _p, -1.0 / _p)
    _r_2 = np.ones_like(_theta)

    _fig, _axes = plt.subplots(1, 2, figsize=(10.0, 3.6))
    _t = np.arange(_n) / float(_n)
    _axes[0].plot(_t[:512], np.asarray(_w)[:512], color="#7c3aed", lw=1.0)
    _axes[0].set_title(f"Weierstrass W_γ (γ={_gamma:.2f}, ŝ*({_p:.1f})={float(_s_hat):.2f})")
    _axes[0].set_xlabel("t (zoom [0, 0.25])")
    _axes[0].set_ylabel("W_γ(t)")
    _axes[0].grid(alpha=0.3)

    _axes[1].plot(_r_2 * _cx, _r_2 * _cy, "k--", lw=1.2, label="ℓ² ball (convex)")
    _axes[1].plot(_r_p * _cx, _r_p * _cy, color="#dc2626", lw=2.0, label=f"ℓ^{_p:.1f} ball (K_p={float(_kp):.2f})")
    _axes[1].set_aspect("equal")
    _axes[1].set_xlim(-1.15, 1.15)
    _axes[1].set_ylim(-1.15, 1.15)
    _axes[1].set_title(f"Unit Ball Geometry ({'Non-convex!' if _p < 1.0 else 'Convex'})")
    _axes[1].legend(fontsize=8)
    _axes[1].grid(alpha=0.3)
    _fig.tight_layout()
    _plot2 = mo.as_html(_fig)
    plt.close(_fig)

    _geom = (
        f"Because $p = {_p:.1f} < 1$, the unit ball pinches inward (non-convex, quasi-triangle constant $K_p = {float(_kp):.2f}$)."
        if _p < 1.0
        else f"Because $p = {_p:.1f} \\ge 1$, the unit ball is convex ($K_p = 1.00$)."
    )
    _note = mo.md(
        "\n\n".join(
            [
                "#### What Is Happening in This Graph?",
                (
                    f"1. **Left — Dense roughness:** Empirical Besov slope $\\hat{{s}}^*({_p:.1f}) = {float(_s_hat):.2f}$ "
                    f"tracks $\\gamma = {_gamma:.2f}$ regardless of $p$ ($B^{{{min(_gamma - 0.1, 0.7):.2f}}}_{{{_p:.1f},2}}$ norm = `{float(_b_norm):.3f}`, "
                    f"Gagliardo seminorm = `{float(_gag):.3f}`).\n"
                    f"2. **Right — Ball geometry:** {_geom}"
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
    DPP_GRADE_STARTER=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v modules/M03-functional-analysis-besov/tests/test_m03.py
    ```
    """)
    return


if __name__ == "__main__":
    app.run()
