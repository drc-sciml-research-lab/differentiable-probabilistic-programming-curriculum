"""Interactive Marimo workbook for M5: Stochastic Processes, Levy/alpha-Stable Laws & LFSM."""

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

    from dpp_core.prng import capture_runtime_metadata, make_key, split_keys
    from dpp_core.processes import (
        ecf_stable_gof,
        empirical_codifference,
        fgn_autocovariance,
        flom_dispersion_curve,
        sample_alpha_stable,
        sample_fbm_davies_harte,
        sample_fgn_davies_harte,
        sample_lfsm_fft,
        sample_lfsn_fft,
    )

    return (
        capture_runtime_metadata,
        ecf_stable_gof,
        empirical_codifference,
        fgn_autocovariance,
        flom_dispersion_curve,
        jax,
        jnp,
        make_key,
        mo,
        np,
        plt,
        sample_alpha_stable,
        sample_fbm_davies_harte,
        sample_fgn_davies_harte,
        sample_lfsm_fft,
        sample_lfsn_fft,
        split_keys,
    )


@app.cell
def _(capture_runtime_metadata, mo):
    _meta = capture_runtime_metadata()
    mo.md(
        "\n\n".join(
            [
                "# M5 Interactive Lab — Lévy/$\\alpha$-Stable Laws, fBm & LFSM",
                (
                    f"**Runtime:** JAX `{_meta['jax_version']}` · backend `{_meta['default_backend']}` · "
                    f"`x64={_meta['x64_enabled']}`  \n"
                    "**Pedagogy:** Step 0 Theory Drawer → Step 1 PRIMM ECF & fBm Covariance Verification → "
                    "Step 2 Interactive $(H, \\alpha)$ LFSM, Codifference & FLOM Explorer."
                ),
            ]
        )
    )
    return


@app.cell
def _(mo):
    _bypass = mo.accordion(
        {
            "Step 0 — Expertise-Reversal Bypass & LFSM Regularity Drawer (Click to expand)": mo.md(
                r"""
                For LFSM $L_{H,\alpha}(t)$ with memory $d = H - 1/\alpha$:
                $$\mathbb{E}\!\left[[L_{H,\alpha}]_{W^{s,p}}^p\right] < \infty \iff s < H \quad\text{and}\quad p < \alpha.$$

                Codifference replaces undefined autocovariance for $\alpha < 2$:
                $$\tau_X(k;\theta) = \log|\varphi_{X_t - X_{t+k}}(\theta)| - \log|\varphi_{X_t}(\theta)| - \log|\varphi_{X_{t+k}}(-\theta)| \xrightarrow{\alpha = 2} \theta^2\operatorname{Cov}(X_t, X_{t+k}).$$
                """
            )
        }
    )
    _bypass
    return


@app.cell
def _(mo):
    gof_btn = mo.ui.run_button(label="Run CMS ECF GoF & Davies-Harte fBm Check")
    mo.vstack([mo.md("### Step 1 — PRIMM Validation: Nolan $S^0$ ECF & fBm Covariance"), gof_btn])
    return (gof_btn,)


@app.cell
def _(
    ecf_stable_gof,
    fgn_autocovariance,
    gof_btn,
    jax,
    jnp,
    make_key,
    mo,
    np,
    plt,
    sample_alpha_stable,
    sample_fgn_davies_harte,
    split_keys,
):
    mo.stop(not gof_btn.value, mo.md("*Click **Run CMS ECF GoF & Davies-Harte fBm Check**.*"))
    _s_c = sample_alpha_stable(make_key(11), (16384,), alpha=1.0, beta=0.6, scale=1.0)
    _gof = ecf_stable_gof(_s_c, alpha=1.0, beta=0.6, scale=1.0)

    _keys = split_keys(make_key(77), 1000)
    _paths = jax.vmap(lambda k: sample_fgn_davies_harte(k, 128, 0.75))(_keys)
    _emp_cov = np.array([float(jnp.mean(_paths[:, : 128 - k] * _paths[:, k:])) for k in range(12)])
    _theo_cov = np.asarray(fgn_autocovariance(jnp.arange(12), 0.75))
    jax.block_until_ready((_gof["max_abs_diff"], _paths))

    _fig, _axes = plt.subplots(1, 2, figsize=(10.0, 3.5))
    _t = np.asarray(_gof["t_grid"])
    _axes[0].plot(_t, np.real(np.asarray(_gof["cf_theo"])), "k-", label="Exact Re[φ]")
    _axes[0].plot(_t, np.real(np.asarray(_gof["ecf"])), "o", ms=4, label="ECF Re[φ̂]")
    _axes[0].plot(_t, np.imag(np.asarray(_gof["cf_theo"])), "b--", label="Exact Im[φ]")
    _axes[0].plot(_t, np.imag(np.asarray(_gof["ecf"])), "s", ms=4, label="ECF Im[φ̂]")
    _axes[0].set_title(f"Nolan S^0 ECF GoF (α=1.0, β=0.6, max diff={float(_gof['max_abs_diff']):.3f})")
    _axes[0].set_xlabel("Frequency t")
    _axes[0].legend(fontsize=8)
    _axes[0].grid(alpha=0.3)

    _lags = np.arange(12)
    _axes[1].plot(_lags, _theo_cov, "k--", lw=1.8, label="Exact fGn γ(k), H=0.75")
    _axes[1].plot(_lags, _emp_cov, "o-", color="#16a34a", label="Davies–Harte emp.")
    _axes[1].set_title("Exact fGn Autocovariance Recovery")
    _axes[1].set_xlabel("Lag k")
    _axes[1].set_ylabel("γ(k)")
    _axes[1].legend(fontsize=8)
    _axes[1].grid(alpha=0.3)
    _fig.tight_layout()
    _plot = mo.as_html(_fig)
    plt.close(_fig)

    _note = mo.md(
        "\n\n".join(
            [
                "#### What Is Happening in This Graph?",
                (
                    f"1. **Left — ECF GoF at the $\\alpha = 1$ boundary:** Even with strong skewness $\\beta = 0.6$, Nolan $S^0$ CMS matches both real and imaginary parts of the exact CF (`max_abs_diff = {float(_gof['max_abs_diff']):.4f}`, RMSE `{float(_gof['rmse']):.4f}`).\n"
                    "2. **Right — Circulant embedding exactness:** Davies–Harte fGn matches the exact autocovariance across lags `0..11` in $O(n \\log n)$ time."
                ),
            ]
        )
    )
    mo.vstack([_plot, _note])
    return


@app.cell
def _(mo):
    alpha_slider = mo.ui.slider(1.1, 2.0, step=0.1, value=1.3, label="Stability index α")
    hurst_slider = mo.ui.slider(0.3, 0.85, step=0.05, value=0.75, label="Self-similarity H")
    lfsm_btn = mo.ui.run_button(label="Run LFSM, Codifference & FLOM Explorer")
    mo.vstack([mo.md("### Step 2 — Interactive $(H, \\alpha)$ LFSM, Codifference & FLOM"), alpha_slider, hurst_slider, lfsm_btn])
    return alpha_slider, hurst_slider, lfsm_btn


@app.cell
def _(
    alpha_slider,
    empirical_codifference,
    flom_dispersion_curve,
    hurst_slider,
    jax,
    jnp,
    lfsm_btn,
    make_key,
    mo,
    np,
    plt,
    sample_fbm_davies_harte,
    sample_lfsm_fft,
    sample_lfsn_fft,
):
    mo.stop(not lfsm_btn.value, mo.md("*Select $(H, \\alpha)$ and click **Run LFSM, Codifference & FLOM Explorer**.*"))
    _alpha = float(alpha_slider.value)
    _h = float(hurst_slider.value)
    _d = _h - 1.0 / _alpha
    _fbm = sample_fbm_davies_harte(make_key(1), 512, _h)
    _lfsm = sample_lfsm_fft(make_key(2), 512, _h, _alpha, mesh=4, trunc=128)
    _lfsn = sample_lfsn_fft(make_key(3), 16384, _h, _alpha, mesh=2, trunc=64)
    _codiff = empirical_codifference(_lfsn, max_lag=12, theta=0.8)
    _sizes = (256, 1024, 4096, 16384)
    _flom = flom_dispersion_curve(_lfsn, jnp.asarray([0.6, 1.0, 2.0], dtype=jnp.float64), sample_sizes=_sizes)
    jax.block_until_ready((_fbm, _lfsm, _codiff, _flom))

    _fig, _axes = plt.subplots(1, 3, figsize=(12.2, 3.5))
    _axes[0].plot(np.asarray(_lfsm), color="#dc2626", lw=1.0, label=f"LFSM (α={_alpha:.1f}, d={_d:+.2f})")
    _axes[0].plot(np.asarray(_fbm), color="#2563eb", lw=1.2, alpha=0.8, label=f"fBm (α=2.0, H={_h:.2f})")
    _axes[0].set_title("Sample Paths: Heavy Jumps vs. Continuous")
    _axes[0].set_xlabel("Step t")
    _axes[0].legend(fontsize=8)
    _axes[0].grid(alpha=0.3)

    _axes[1].stem(np.arange(13), np.asarray(_codiff), basefmt="k-")
    _axes[1].set_title("Empirical Codifference τ(k; θ=0.8)")
    _axes[1].set_xlabel("Lag k")
    _axes[1].set_ylabel("τ(k)")
    _axes[1].grid(alpha=0.3)

    _f_np = np.asarray(_flom)
    for _i, _p in enumerate((0.6, 1.0, 2.0)):
        _axes[2].loglog(_sizes, _f_np[_i], "o-", label=f"p={_p:.1f} ({'<' if _p < _alpha else '>='}α)")
    _axes[2].set_title("FLOM Dispersion vs. Sample Size N")
    _axes[2].set_xlabel("Sample size N")
    _axes[2].set_ylabel("(mean |X|^p)^(1/p)")
    _axes[2].legend(fontsize=8)
    _axes[2].grid(alpha=0.3, which="both")
    _fig.tight_layout()
    _plot2 = mo.as_html(_fig)
    plt.close(_fig)

    _note2 = mo.md(
        "\n\n".join(
            [
                "#### What Is Happening in This Graph?",
                (
                    f"1. **Left — Sample paths:** True memory parameter $d = H - 1/\\alpha = {_d:+.3f}$. When $\\alpha < 2$, rare giant jumps dominate the trajectory even if $d \\approx 0$.\n"
                    "2. **Middle — Codifference:** Remains finite and well-posed for every $\\alpha \\in (0, 2]$, decaying toward `0` when $d \\approx 0$ and staying positive when $d > 0$.\n"
                    f"3. **Right — FLOM stability:** Curves with $p < \\alpha = {_alpha:.1f}$ flatten out; curves with $p \\ge \\alpha$ (like $p = 2.0$ when $\\alpha < 2$) drift upward via extreme draws."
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
    DPP_GRADE_STARTER=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v modules/M05-stochastic-levy-lfsm/tests/test_m05.py
    ```
    """)
    return


if __name__ == "__main__":
    app.run()
