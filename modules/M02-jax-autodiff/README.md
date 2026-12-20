# M2 — Functional-Pure Computing, JAX & Automatic Differentiation

- **Track(s):** `full_research`, `sciml_modeling`
- **Depth:** `1` · **Tier:** `foundations` · **Hours:** `16–20 h`
- **Prerequisites:** `M0`
- **Deliverable:** Equinox damped fixed-point solver with `@jax.custom_vjp` (IFT) and XLA recompilation / latency micro-benchmark.

```bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v \
  tests/test_m02_assessments.py modules/M02-jax-autodiff/tests/test_m02.py

JAX_ENABLE_X64=1 uv run --frozen marimo edit \
  modules/M02-jax-autodiff/workbooks/jax_autodiff_lab.py

uv run --frozen modules/M02-jax-autodiff/simulations/ift_recompilation_benchmark.py --no-plot
```
