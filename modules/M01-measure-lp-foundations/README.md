# M1 — Measure, Integration & $L^p$ Foundations

- **Track(s):** `full_research`, `regularity_diagnostics`
- **Depth:** `1` · **Tier:** `foundations` · **Hours:** `18–22 h`
- **Prerequisites:** `M0`
- **Theory Gate:** `tonelli_layer_cake_moment_boundary: p < alpha`
- **Deliverable:** Pure-JAX `float64` Gil-Pelaez / FFT characteristic-function inverter (Cauchy $\alpha = 1$ vs. Gaussian $\alpha = 2$).

## Quick Start

```bash
# Run M1 numerical and assessment tests
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v \
  tests/test_m01_assessments.py modules/M01-measure-lp-foundations/tests/test_m01.py

# Launch interactive Marimo lab
JAX_ENABLE_X64=1 uv run --frozen marimo edit \
  modules/M01-measure-lp-foundations/workbooks/measure_lp_lab.py

# Run standalone PEP 723 CF inversion sweep
uv run --frozen modules/M01-measure-lp-foundations/simulations/cf_inversion_sweep.py --no-plot
```

## Module Map

- `notes/`: 4 graduate notes covering Lebesgue/Tonelli integration, layer-cake moments, convergence modes, and Gil-Pelaez/FFT characteristic-function inversion.
- `workbooks/measure_lp_lab.py`: Interactive Marimo workbook (Step 0 bypass drawer, Step 1 PRIMM Cauchy vs. Gaussian CF inversion, Step 2 interactive $(\alpha, \beta, p)$ moment & tail explorer).
- `simulations/cf_inversion_sweep.py`: Standalone benchmark verifying midpoint Gil-Pelaez vs. FFT inversion errors in `float64`.
- `assessments/`: 10 MCQs (30 unique `M1-MISC-*` misconceptions), 4 short-answer proofs (`moment_divergence_for_p_ge_alpha`), weighted rubric, and calibrated exemplars.
- `labs/starter/lab_stub.py`: Backward-faded JAX lab graded via `DPP_GRADE_STARTER=1`.
- `mini_project/`: Reproducible CF-inversion & tail-boundary audit brief and report template.
