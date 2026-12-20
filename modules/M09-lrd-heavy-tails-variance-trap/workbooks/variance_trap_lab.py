"""Interactive Marimo workbook for M9: Long-Range Dependence, Heavy Tails & The Variance Trap.

Follows ADR-0002 (Marimo x JAX reactivity contract):
- All compiled JAX kernels live in pure functions under src/dpp_core/ (no reactive globals).
- Expensive runs are gated behind mo.ui.run_button + mo.stop.
- Async JAX arrays are synchronized with jax.block_until_ready before rendering.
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

    from dpp_core.estimators import (
        diagnose_false_lrd_via_shuffle,
        estimate_besov_flom_hurst,
        estimate_hurst_dfa,
        estimate_hurst_mfdfa,
        estimate_hurst_wavelet_logabs,
        theoretical_mfdfa_hq,
    )
    from dpp_core.prng import capture_runtime_metadata, make_key
    from dpp_core.processes import sample_alpha_stable, sample_fgn_davies_harte, sample_lfsn_fft

    return (
        capture_runtime_metadata,
        diagnose_false_lrd_via_shuffle,
        estimate_besov_flom_hurst,
        estimate_hurst_dfa,
        estimate_hurst_mfdfa,
        estimate_hurst_wavelet_logabs,
        jax,
        jnp,
        make_key,
        mo,
        np,
        plt,
        sample_alpha_stable,
        sample_fgn_davies_harte,
        sample_lfsn_fft,
        theoretical_mfdfa_hq,
    )


@app.cell
def _(capture_runtime_metadata, mo):
    meta = capture_runtime_metadata()
    mo.md(
        f"""
        # M9 Interactive Lab — The Variance Trap & MF-DFA Crossover

        **Runtime:** JAX `{meta['jax_version']}` · backend `{meta['default_backend']}` · `x64={meta['x64_enabled']}`  
        **Pedagogy:** Step 0 Expertise-Reversal Check → Step 1 Productive Failure (PRIMM) → Step 2 Interactive Crossover Explorer → Step 3 Backward-Faded Shuffle Diagnostic.
        """
    )


@app.cell
def _(mo):
    bypass_check = mo.accordion(
        {
            "Step 0 — Expertise-Reversal Bypass & Theory Drawer (Click to expand)": mo.md(
                r"""
                If you can already **prove** why $h(q) = H - 1/\alpha + 1/q$ for $q > \alpha$ on LFSM
                and explain why `db3` kills linear trends in $x_t$ (quadratic in $Y_t$), skip directly
                to **Step 2** and the **mini-project brief**. Otherwise work sequentially through Step 1.

                **Core identity:**
                $$d = H - \frac{1}{\alpha}, \qquad h(q) = \begin{cases} H & q \le \alpha, \\ d + \frac{1}{q} & q > \alpha. \end{cases}$$
                """
            )
        }
    )
    bypass_check


@app.cell
def _(mo):
    primm_prediction = mo.ui.dropdown(
        options={
            "Select a prediction...": "none",
            "h(2) ≈ 0.77 (matches 1/alpha)": "h_eq_inv_alpha",
            "h(2) ≈ 0.50 (masks heavy tail completely)": "h_eq_half",
            "h(2) -> +infinity (diverges)": "h_inf",
        },
        value="Select a prediction...",
        label="Step 1 — PRIMM Predict Before Run: For pure i.i.d. alpha=1.3 noise (d=0), what will classical L^2 DFA report for h(2)?",
    )
    pf_run_btn = mo.ui.run_button(label="Run Productive-Failure Experiment")
    mo.vstack([primm_prediction, pf_run_btn])
    return pf_run_btn, primm_prediction


@app.cell
def _(
    diagnose_false_lrd_via_shuffle,
    estimate_hurst_dfa,
    estimate_hurst_wavelet_logabs,
    jax,
    make_key,
    mo,
    pf_run_btn,
    primm_prediction,
    sample_alpha_stable,
    sample_fgn_davies_harte,
):
    mo.stop(
        not pf_run_btn.value,
        mo.md("*Commit to a prediction above, then click **Run Productive-Failure Experiment**.*"),
    )
    x_iid = sample_alpha_stable(make_key(101), (4096,), alpha=1.3, beta=0.0, scale=1.0)
    x_fgn = sample_fgn_davies_harte(make_key(202), 4096, hurst=0.77)

    dfa_iid = estimate_hurst_dfa(x_iid)
    wav_iid = estimate_hurst_wavelet_logabs(x_iid)
    shuf_iid = diagnose_false_lrd_via_shuffle(make_key(303), x_iid)
    dfa_fgn = estimate_hurst_dfa(x_fgn)
    wav_fgn = estimate_hurst_wavelet_logabs(x_fgn)
    jax.block_until_ready((dfa_iid, wav_iid, shuf_iid["d_hat"], dfa_fgn, wav_fgn))

    verdict = (
        "**Prediction matched!** Classical $L^2$ DFA fell into the variance trap."
        if primm_prediction.value == "h_eq_half"
        else "**Productive failure!** Notice how $L^2$ DFA masked the tail and reported `~0.50`."
    )
    mo.md(
        f"""
        ### Consolidation — Two Signals With Identical $H \\approx 0.77$

        {verdict}

        | Process | Classical $L^2$ DFA $h(2)$ | `db3` Log-Abs Wavelet $\\hat{{H}}$ | Shuffled $\\hat{{H}}_{{\\text{{shuf}}}}$ | Memory $\\hat{{d}} = \\hat{{H}} - \\hat{{H}}_{{\\text{{shuf}}}}$ | False-LRD Flag |
        | :--- | :---: | :---: | :---: | :---: | :---: |
        | **i.i.d. $\\alpha = 1.3$ ($d=0$)** | `{float(dfa_iid):.3f}` | `{float(wav_iid):.3f}` | `{float(shuf_iid['h_shuffled']):.3f}` | `{float(shuf_iid['d_hat']):+.3f}` | `{bool(shuf_iid['is_false_lrd'])}` |
        | **Gaussian fGn ($H=0.77$)** | `{float(dfa_fgn):.3f}` | `{float(wav_fgn):.3f}` | *(~0.50)* | *(~+0.27)* | `False` |
        """
    )


@app.cell
def _(mo):
    alpha_slider = mo.ui.slider(1.1, 2.0, step=0.1, value=1.4, label="Stability index alpha (Nolan S^0)")
    hurst_slider = mo.ui.slider(0.25, 0.85, step=0.05, value=0.80, label="Self-similarity H")
    trend_slider = mo.ui.slider(0.0, 0.05, step=0.01, value=0.0, label="Additive linear trend slope")
    sweep_btn = mo.ui.run_button(label="Run LFSM Crossover Sweep")
    mo.vstack([mo.md("### Step 2 — Interactive LFSM Crossover Explorer"), alpha_slider, hurst_slider, trend_slider, sweep_btn])
    return alpha_slider, hurst_slider, sweep_btn, trend_slider


@app.cell
def _(
    alpha_slider,
    estimate_besov_flom_hurst,
    estimate_hurst_mfdfa,
    estimate_hurst_wavelet_logabs,
    hurst_slider,
    jax,
    jnp,
    make_key,
    mo,
    np,
    plt,
    sample_lfsn_fft,
    sweep_btn,
    theoretical_mfdfa_hq,
    trend_slider,
):
    mo.stop(
        not sweep_btn.value,
        mo.md("*Adjust $(H, \\alpha, \\text{trend})$ and click **Run LFSM Crossover Sweep** (lazy-safe compute gate).*"),
    )
    alpha = float(alpha_slider.value)
    hurst = float(hurst_slider.value)
    slope = float(trend_slider.value)
    n = 4096
    qs = jnp.asarray([0.4, 0.8, 1.2, 1.6, 2.0, 3.0, 4.0], dtype=jnp.float64)
    scales = (16, 32, 64, 128, 256, 512)

    x_raw = sample_lfsn_fft(make_key(77), n, hurst=hurst, alpha=alpha, mesh=4, trunc=256)
    t_grid = jnp.arange(n, dtype=jnp.float64) - 0.5 * n
    x = x_raw + slope * t_grid

    h_emp = estimate_hurst_mfdfa(x, scales=scales, qs=qs)
    h_theo = theoretical_mfdfa_hq(qs, hurst, alpha)
    h_wav = estimate_hurst_wavelet_logabs(x, min_level=2, max_level=7)
    h_flom = estimate_besov_flom_hurst(x, p=0.6, min_level=2, max_level=7)
    jax.block_until_ready((h_emp, h_theo, h_wav, h_flom))

    d_val = hurst - 1.0 / alpha
    dfa_q2_emp = float(h_emp[4])
    dfa_q2_theo = float(h_theo[4])
    q2_bias = dfa_q2_theo - hurst
    if d_val > 0.02:
        regime_note = f"persistent long memory ($d = {d_val:+.3f} > 0$) layered on top of tail self-similarity $1/\\alpha = {1.0/alpha:.3f}$"
    elif d_val < -0.02:
        regime_note = f"antipersistent memory ($d = {d_val:+.3f} < 0$) pulling $H$ below $1/\\alpha = {1.0/alpha:.3f}$"
    else:
        regime_note = f"near-memoryless heavy-tailed noise ($d = {d_val:+.3f} \\approx 0$): virtually all apparent scaling comes from $1/\\alpha = {1.0/alpha:.3f}$, not temporal dependence"

    trend_note = (
        f"Because the linear trend slope is nonzero (`{slope:.2f}`), integrating $x_t$ creates a quadratic drift in $Y_t$; "
        "`db3`'s 3 vanishing moments annihilate it identically, keeping the green line pinned near $H$."
        if slope > 0.0
        else "Try raising the **linear trend slope** slider above `0`: the green `db3` line stays pinned near $H$ because integration turns a linear trend in $x_t$ into a quadratic in $Y_t$, which `db3`'s 3 vanishing moments annihilate identically."
    )

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.plot(np.asarray(qs), np.asarray(h_theo), "k--", lw=2.0, label="Theory h(q)")
    ax.plot(np.asarray(qs), np.asarray(h_emp), "o-", lw=1.8, label="Empirical MF-DFA")
    ax.axhline(float(h_wav), color="tab:green", ls="-.", label=f"db3 log-abs = {float(h_wav):.3f}")
    ax.axhline(float(h_flom), color="tab:purple", ls=":", label=f"Besov FLOM (p=0.6) = {float(h_flom):.3f}")
    ax.axvline(alpha, color="gray", ls="--", alpha=0.6, label=f"alpha = {alpha:.1f}")
    ax.set_xlabel("Moment order q")
    ax.set_ylabel("Exponent h(q)")
    ax.set_title(f"LFSM (alpha={alpha:.1f}, H={hurst:.2f}, d={d_val:+.3f}, trend={slope:.2f})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    plot_html = mo.as_html(fig)
    plt.close(fig)

    discussion = mo.md(
        f"""
        #### What Is Happening in This Graph?

        1. **Left of the dashed line ($q \\le \\alpha = {alpha:.1f}$):** Moments are finite ($\\mathbb{{E}}[|X|^q] < \\infty$). The Law of Large Numbers holds, so MF-DFA, `db3` log-abs (`{float(h_wav):.3f}`), and Besov/FLOM (`{float(h_flom):.3f}`) all stay anchored near the true self-similarity $H = {hurst:.2f}$.
        2. **Right of $\\alpha$ ($q > \\alpha$):** Moments diverge. A single giant jump ($M_N \\asymp N^{{1/\\alpha}}$) dominates the fluctuation sum and bends the curve onto $h(q) = d + 1/q$ — manufacturing **spurious multifractality** on a strictly mono-self-similar LFSM. At classical $L^2$ DFA ($q = 2$), theory pulls $h(2)$ to **`{dfa_q2_theo:.3f}`** (empirical `{dfa_q2_emp:.3f}`, asymptotic bias **`{q2_bias:+.3f}`** relative to $H$).
        3. **Memory vs. tails ($d = H - 1/\\alpha$):** This slider setting represents {regime_note}. Run a shuffle check (Step 1) before calling $H > 0.5$ "long memory."
        4. **Trend immunity (`db3`):** {trend_note}
        """
    )
    mo.vstack([plot_html, discussion])


@app.cell
def _(mo):
    mo.md("""
    ### Step 3 — Backward-Faded Exercise (Bridge to `labs/starter/lab_stub.py`)

    1. Open `labs/starter/lab_stub.py`. Notice `estimate_hurst_mfdfa` leaves the `q == 0` branch and QR detrending blank.
    2. Run `DPP_GRADE_STARTER=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v modules/M09-lrd-heavy-tails-variance-trap/tests/test_m09.py`.
    3. Implement each function until all 6 verification gates pass—especially the `db3` linear-trend invariance test and the finite `jax.grad` check at `alpha = 1.4, p = 0.8`.
    """)


if __name__ == "__main__":
    app.run()
