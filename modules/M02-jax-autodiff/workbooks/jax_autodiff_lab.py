"""Interactive Marimo workbook for M2: Functional-Pure Computing, JAX & Automatic Differentiation."""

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

    from dpp_core.autodiff import (
        DampedFixedPointSolver,
        benchmark_unrolled_vs_ift,
        count_jit_compilations,
        solve_fixed_point_ift,
    )
    from dpp_core.prng import capture_runtime_metadata, make_key
    from dpp_core.testing import complex_step_grad

    return (
        DampedFixedPointSolver,
        benchmark_unrolled_vs_ift,
        capture_runtime_metadata,
        complex_step_grad,
        count_jit_compilations,
        jax,
        jnp,
        make_key,
        mo,
        np,
        plt,
        solve_fixed_point_ift,
    )


@app.cell
def _(capture_runtime_metadata, mo):
    _meta = capture_runtime_metadata()
    mo.md(
        "\n\n".join(
            [
                "# M2 Interactive Lab — JAX Purity, Implicit Differentiation (IFT) & XLA Caching",
                (
                    f"**Runtime:** JAX `{_meta['jax_version']}` · backend `{_meta['default_backend']}` · "
                    f"`x64={_meta['x64_enabled']}`  \n"
                    "**Pedagogy:** Step 0 IFT Derivation Drawer → Step 1 PRIMM Gradcheck & Recompilation Audit → "
                    "Step 2 Interactive Damping Convergence & Unrolled vs. IFT Benchmark."
                ),
            ]
        )
    )
    return


@app.cell
def _(mo):
    _bypass = mo.accordion(
        {
            "Step 0 — Expertise-Reversal Bypass & IFT Adjoint Drawer (Click to expand)": mo.md(
                r"""
                At a fixed point $z^* = F(z^*, \theta)$, differentiating implicitly gives:
                $$(I - J_z^\top) v = g = \frac{\partial \mathcal{L}}{\partial z^*}, \qquad \frac{\partial \mathcal{L}}{\partial \theta} = J_\theta^\top v.$$
                Solving $v = g + J_z^\top v$ matrix-free with `jax.vjp` runs in $O(1)$ activation memory.
                """
            )
        }
    )
    _bypass
    return


@app.cell
def _(mo):
    chk_btn = mo.ui.run_button(label="Run Custom-VJP Gradcheck & XLA Recompilation Test")
    mo.vstack([mo.md("### Step 1 — PRIMM: `@jax.custom_vjp` vs. Complex-Step & `jax.jit` Traces"), chk_btn])
    return (chk_btn,)


@app.cell
def _(
    DampedFixedPointSolver,
    chk_btn,
    complex_step_grad,
    count_jit_compilations,
    jax,
    jnp,
    make_key,
    mo,
    solve_fixed_point_ift,
):
    mo.stop(not chk_btn.value, mo.md("*Click **Run Custom-VJP Gradcheck & XLA Recompilation Test**.*"))
    _solver = DampedFixedPointSolver(8, make_key(7), spectral_scale=0.55, damping=0.6, tol=1e-13)
    _th = jnp.asarray([0.7, 0.2], dtype=jnp.float64)
    _x = jnp.linspace(-0.4, 0.4, 8, dtype=jnp.float64)

    def _loss(a0: jax.Array) -> jax.Array:
        _z = solve_fixed_point_ift(jnp.stack([a0, _th[1]]), _solver.w_mat, _x, damping=0.6, tol=1e-13)
        return 0.5 * jnp.sum(_z * _z)

    _g_ift = jax.grad(_loss)(_th[0])
    _g_cs = complex_step_grad(_loss, _th[0], h=1e-20)
    _err = float(jnp.abs(_g_ift - _g_cs))

    _same = count_jit_compilations(lambda z: jnp.sin(z) ** 2, [jnp.ones(16)] * 4)
    _varied = count_jit_compilations(
        lambda z: jnp.sin(z) ** 2, [jnp.ones(8), jnp.ones(16), jnp.ones(32), jnp.ones(64)]
    )
    jax.block_until_ready((_g_ift, _g_cs))

    mo.md(
        "\n\n".join(
            [
                "#### Verification Results",
                (
                    "| Check | Result | Target |\n"
                    "| :--- | :---: | :---: |\n"
                    f"| **IFT `@jax.custom_vjp` grad** | `{float(_g_ift):.12f}` | matches complex-step |\n"
                    f"| **Complex-step grad (`h=1e-20`)** | `{float(_g_cs):.12f}` | exact analytic reference |\n"
                    f"| **Absolute gradient error** | `{_err:.2e}` | `< 1e-10` |\n"
                    f"| **JIT traces (4 × shape `(16,)`)** | `{_same}` compile | `1` (cache hit) |\n"
                    f"| **JIT traces (4 distinct shapes)** | `{_varied}` compiles | `4` (recompilation storm) |"
                ),
                (
                    "Notice how matrix-free IFT matches the holomorphic complex-step derivative to near machine precision "
                    "in `float64`, while varying input shapes multiplies XLA compilation count."
                ),
            ]
        )
    )
    return


@app.cell
def _(mo):
    damp_slider = mo.ui.slider(0.2, 1.0, step=0.1, value=0.7, label="Damping λ")
    bench_btn = mo.ui.run_button(label="Run Damping Convergence & IFT vs. Unrolled Benchmark")
    mo.vstack([mo.md("### Step 2 — Interactive Damping & Latency Explorer"), damp_slider, bench_btn])
    return bench_btn, damp_slider


@app.cell
def _(bench_btn, benchmark_unrolled_vs_ift, damp_slider, jax, mo, np, plt):
    mo.stop(not bench_btn.value, mo.md("*Select damping λ and click **Run Damping Convergence & IFT vs. Unrolled Benchmark**.*"))
    _lam = float(damp_slider.value)
    _res = benchmark_unrolled_vs_ift(dim=16, n_iters=60, damping=_lam)
    jax.block_until_ready((_res["grad_ift"], _res["grad_unrolled"]))

    _fig, _axes = plt.subplots(1, 2, figsize=(10.0, 3.5), constrained_layout=True)
    _axes[0].semilogy(np.arange(1, len(_res["residuals"]) + 1), np.maximum(_res["residuals"], 1e-16), "o-", ms=3, color="#2563eb")
    _axes[0].axhline(1e-13, color="#dc2626", ls="--", label="Tolerance 1e-13")
    _axes[0].set_title(f"Fixed-Point Residual Decay (λ={_lam:.1f})")
    _axes[0].set_xlabel("Iteration k")
    _axes[0].set_ylabel(r"$\|z_{k+1} - z_k\|_2$")
    _axes[0].legend(fontsize=8)
    _axes[0].grid(alpha=0.3, which="both")

    _axes[1].bar(["IFT (custom_vjp)", "Unrolled (scan=60)"], [_res["ift_ms"], _res["unrolled_ms"]], color=["#16a34a", "#f97316"])
    _axes[1].set_title("CPU Gradient Latency (ms / call)")
    _axes[1].set_ylabel("ms")
    _axes[1].grid(alpha=0.3, axis="y")
    _plot = mo.as_html(_fig)
    plt.close(_fig)

    _note = mo.md(
        "\n\n".join(
            [
                "#### What Is Happening in This Graph?",
                (
                    f"1. **Left — Contraction decay:** Residuals drop geometrically on a log-linear slope to `1e-13` (adjust $\\lambda$ toward `0.2` to see under-damped slowing).\n"
                    f"2. **Right — IFT vs. Unrolled:** Max gradient difference = `{_res['max_grad_diff']:.2e}`; IFT = `{_res['ift_ms']:.3f} ms` vs. Unrolled = `{_res['unrolled_ms']:.3f} ms` with $O(1)$ activation memory."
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
    DPP_GRADE_STARTER=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v modules/M02-jax-autodiff/tests/test_m02.py
    ```
    """)
    return


if __name__ == "__main__":
    app.run()
