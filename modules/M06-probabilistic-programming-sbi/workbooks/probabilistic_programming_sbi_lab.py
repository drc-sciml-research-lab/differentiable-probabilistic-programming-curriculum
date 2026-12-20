"""Interactive Marimo workbook for M6: Differentiable Probabilistic Programming & Inference."""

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

    from dpp_core.inference.ppl_benchmarks import (
        compare_pathwise_vs_score_elbo_grad,
        diagnose_hmc_heavy_tail_ergodicity,
        run_hierarchical_sbc_benchmark,
        run_tempered_smc_1d,
    )
    from dpp_core.prng import capture_runtime_metadata

    return (
        capture_runtime_metadata,
        compare_pathwise_vs_score_elbo_grad,
        diagnose_hmc_heavy_tail_ergodicity,
        jnp,
        jr,
        mo,
        np,
        plt,
        run_hierarchical_sbc_benchmark,
        run_tempered_smc_1d,
    )


@app.cell
def _(capture_runtime_metadata, mo):
    _meta = capture_runtime_metadata()
    mo.md(
        "\n\n".join(
            [
                "# M6 Interactive Lab — Probabilistic Programming, Heavy Tails & SBC",
                (
                    f"**Runtime:** JAX `{_meta['jax_version']}` · backend `{_meta['default_backend']}` · "
                    f"`x64={_meta['x64_enabled']}`  \n"
                    "**Pedagogy:** Step 0 M5 Quickstart & Ergodicity Drawer → Step 1 PRIMM NUTS vs. ELBO → "
                    "Step 2 Tempered SMC & SBC Calibration Explorer."
                ),
            ]
        )
    )
    return


@app.cell
def _(mo):
    _bypass = mo.accordion(
        {
            "Step 0 — M5 Quickstart Primer & Livingstone Ergodicity Drawer (Click to expand)": mo.md(
                r"""
                **M5 Primer (for SciML Track bypass):** For a symmetric $\alpha$-stable law with stability index
                $\alpha \in (0, 2]$, $\mathbb{E}[|X|^p] < \infty$ iff $p < \alpha$. The Cauchy law ($\alpha = 1$)
                has density $\pi(x) = [\pi(1+x^2)]^{-1}$ and potential $U(x) = \log(1+x^2)$.

                **Livingstone et al. (2019):** Standard Euclidean HMC/NUTS loses geometric ergodicity when tails decay
                slower than $e^{-|x|}$ because $U'(x) = 2x/(1+x^2) \to 0$ as $|x|\to\infty$, producing flat-gradient
                excursions and inflated U-turn trees. Meanwhile, for variational inference, pathwise reparameterization
                differentiates through $z = \mu + \sigma\varepsilon$ directly, while REINFORCE requires
                `jax.lax.stop_gradient` around $z$ and $\log p(z) - \log q(z)$.
                """
            )
        }
    )
    _bypass
    return


@app.cell
def _(mo):
    step1_btn = mo.ui.run_button(label="Run BlackJAX NUTS & ELBO Variance Audit")
    mo.vstack([mo.md("### Step 1 — PRIMM: Heavy-Tail NUTS Mixing & Pathwise vs. REINFORCE ELBO"), step1_btn])
    return (step1_btn,)


@app.cell
def _(
    compare_pathwise_vs_score_elbo_grad,
    diagnose_hmc_heavy_tail_ergodicity,
    jr,
    mo,
    step1_btn,
):
    mo.stop(not step1_btn.value, mo.md("*Click **Run BlackJAX NUTS & ELBO Variance Audit**.*"))
    _k1, _k2 = jr.split(jr.key(2026), 2)
    _erg = diagnose_hmc_heavy_tail_ergodicity(_k1, n_samples=450, n_warmup=200)
    _elbo = compare_pathwise_vs_score_elbo_grad(_k2, mu=0.5, log_sigma=-0.2, n_mc=512, n_trials=20)
    mo.md(
        "\n\n".join(
            [
                "#### BlackJAX NUTS Diagnostics: $\\mathcal{N}(0, 1)$ vs. Cauchy$(0, 1)$",
                (
                    "| Target | Lag-1 ACF | Max $\\lvert x \\rvert$ | Mean Leapfrog Steps | Adapted $\\epsilon$ |\n"
                    "| :--- | :---: | :---: | :---: | :---: |\n"
                    f"| **Gaussian** $\\mathcal{{N}}(0,1)$ | `{_erg['gaussian']['acf1']:.3f}` | `{_erg['gaussian']['max_abs']:.2f}` | `{_erg['gaussian']['mean_leapfrog_steps']:.2f}` | `{_erg['gaussian']['step_size']:.3f}` |\n"
                    f"| **Cauchy** $(\\alpha=1)$ | `{_erg['cauchy']['acf1']:.3f}` | `{_erg['cauchy']['max_abs']:.2f}` | `{_erg['cauchy']['mean_leapfrog_steps']:.2f}` | `{_erg['cauchy']['step_size']:.3f}` |"
                ),
                (
                    f"Ratios (Cauchy / Gaussian): leapfrog steps = **`{_erg['leapfrog_ratio']:.2f}x`**, "
                    f"tail excursion = **`{_erg['tail_excursion_ratio']:.2f}x`**."
                ),
                "#### ELBO Gradient Estimator Variance & NumPyro `SVI` Fit",
                (
                    "| Estimator | Mean Estimate | Exact $\\partial_\\mu \\mathrm{ELBO}$ | Empirical Variance |\n"
                    "| :--- | :---: | :---: | :---: |\n"
                    f"| **Pathwise (reparameterized)** | `{_elbo['mean_pathwise_grad']:.4f}` | `{_elbo['exact_grad_mu']:.4f}` | `{_elbo['var_pathwise']:.3e}` |\n"
                    f"| **REINFORCE (score-function)** | `{_elbo['mean_score_grad']:.4f}` | `{_elbo['exact_grad_mu']:.4f}` | `{_elbo['var_score']:.3e}` |"
                ),
                (
                    f"Variance reduction factor = **`{_elbo['variance_reduction_factor']:.1f}x`**. "
                    f"NumPyro `SVI(Trace_ELBO)` recovers $\\mu = {_elbo['svi_mu']:.3f}$, $\\sigma = {_elbo['svi_sigma']:.3f}$ "
                    "(target $\\mathcal{N}(2.0, 0.5)$)."
                ),
            ]
        )
    )
    return


@app.cell
def _(mo):
    n_sbc_slider = mo.ui.slider(80, 160, step=20, value=120, label="SBC datasets")
    step2_btn = mo.ui.run_button(label="Run Tempered SMC & SBC Calibration Audit")
    mo.vstack([mo.md("### Step 2 — Tempered SMC & Simulation-Based Calibration (Exact vs. Equinox NPE)"), n_sbc_slider, step2_btn])
    return n_sbc_slider, step2_btn


@app.cell
def _(
    jnp,
    jr,
    mo,
    n_sbc_slider,
    np,
    plt,
    run_hierarchical_sbc_benchmark,
    run_tempered_smc_1d,
    step2_btn,
):
    mo.stop(not step2_btn.value, mo.md("*Select SBC count and click **Run Tempered SMC & SBC Calibration Audit**.*"))
    _k_smc, _k_sbc = jr.split(jr.key(101), 2)
    _y_obs = jnp.asarray(1.5, dtype=jnp.float64)
    _smc = run_tempered_smc_1d(
        _k_smc,
        lambda th: -0.5 * ((_y_obs - th) / 0.5) ** 2,
        lambda k, n: jr.normal(k, (n,), dtype=jnp.float64),
        n_particles=400,
        n_temps=8,
    )
    _n_sbc = int(n_sbc_slider.value)
    _sbc = run_hierarchical_sbc_benchmark(_k_sbc, n_sbc=_n_sbc, n_posterior=99)

    _fig, _axes = plt.subplots(1, 3, figsize=(11.2, 3.4), constrained_layout=True)
    _grid = np.linspace(-0.5, 2.8, 200)
    _exact_pdf = np.exp(-0.5 * ((_grid - 1.2) / np.sqrt(0.2)) ** 2) / np.sqrt(2.0 * np.pi * 0.2)
    _axes[0].hist(_smc["particles"], bins=22, density=True, color="#2563eb", alpha=0.65, label="Tempered SMC")
    _axes[0].plot(_grid, _exact_pdf, "k-", lw=2.0, label="Exact N(1.2, 0.2)")
    _axes[0].set_title(f"SMC Posterior (mean={_smc['mean']:.2f}, sd={_smc['std']:.2f})")
    _axes[0].set_xlabel("θ")
    _axes[0].set_ylabel("Density")
    _axes[0].legend(fontsize=8)
    _axes[0].grid(alpha=0.25)

    _expected = _n_sbc / 10.0
    for _ax, _ranks, _title, _pval, _cov, _color in (
        (_axes[1], _sbc["exact_ranks"], "Conjugate SBC", _sbc["exact_ks_pvalue"], _sbc["exact_coverage_90"], "#16a34a"),
        (_axes[2], _sbc["npe_ranks"], "Equinox NPE SBC", _sbc["npe_ks_pvalue"], _sbc["npe_coverage_90"], "#9333ea"),
    ):
        _ax.hist(_ranks, bins=10, range=(0, 99), color=_color, alpha=0.72, edgecolor="white")
        _ax.axhline(_expected, color="k", ls="--", lw=1.2, label="Uniform")
        _ax.set_title(f"{_title} (p={_pval:.2f}, cov90={_cov:.2f})")
        _ax.set_xlabel("Rank r ∈ [0, 99]")
        _ax.set_ylabel("Count")
        _ax.legend(fontsize=8)
        _ax.grid(alpha=0.25)
    _plot = mo.as_html(_fig)
    plt.close(_fig)

    _note = mo.md(
        "\n\n".join(
            [
                "#### What Is Happening in This Figure?",
                (
                    f"1. **Left — Tempered SMC:** Incremental reweighting $(\\gamma_{{t+1}}-\\gamma_t)\\log\\mathcal{{L}}$ "
                    f"with RWM rejuvenation recovers the conjugate posterior $\\mathcal{{N}}(1.20, 0.447^2)$ "
                    f"(empirical mean **`{_smc['mean']:.3f}`**, SD **`{_smc['std']:.3f}`**).\n"
                    f"2. **Middle & Right — SBC calibration:** Exact conjugate KS $p = {_sbc['exact_ks_pvalue']:.3f}$ "
                    f"(90% coverage **`{_sbc['exact_coverage_90']:.3f}`**) vs. amortized Equinox NPE KS "
                    f"$p = {_sbc['npe_ks_pvalue']:.3f}$ (90% coverage **`{_sbc['npe_coverage_90']:.3f}`**). "
                    "Remember: uniform ranks are necessary but not sufficient because returning the prior also passes SBC."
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
    DPP_GRADE_STARTER=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v modules/M06-probabilistic-programming-sbi/tests/test_m06.py
    ```
    """)
    return


if __name__ == "__main__":
    app.run()
