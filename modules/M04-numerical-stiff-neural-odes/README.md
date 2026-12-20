# M4 — Numerical Analysis, Stiff Solvers & Differentiable ODEs

- **Track(s):** `full_research`, `sciml_modeling`
- **Depth:** `2` · **Tier:** `foundations` · **Hours:** `20–24 h`
- **Prerequisites:** `M2` *(corequisite: `M3`)*
- **Deliverable:** Diffrax stiff-ODE lab comparing `BacksolveAdjoint`, `RecursiveCheckpointAdjoint`, and `ImplicitAdjoint` on bias, stability, and convergence order.

```bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v \
  tests/test_m04_assessments.py modules/M04-numerical-stiff-neural-odes/tests/test_m04.py

JAX_ENABLE_X64=1 uv run --frozen marimo edit \
  modules/M04-numerical-stiff-neural-odes/workbooks/stiff_neural_odes_lab.py

uv run --frozen modules/M04-numerical-stiff-neural-odes/simulations/stiff_adjoint_benchmark.py --no-plot
```
