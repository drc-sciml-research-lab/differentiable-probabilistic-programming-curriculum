# M3 — Functional Analysis, Operators & Regularity Spaces

- **Track(s):** `full_research`, `regularity_diagnostics`
- **Depth:** `2` · **Tier:** `foundations` · **Hours:** `24–30 h`
- **Prerequisites:** `M1`
- **Theory Gates:** `quasi_banach_geometry_p_lt_1`, `gagliardo_and_besov_wavelet_norm_equivalence`
- **Deliverable:** Periodized orthogonal wavelet filter bank (`lax.conv_general_dilated`) estimating empirical $B^s_{p,q}$ norms and $W^{s,p}$ seminorms.

## Quick Start

```bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v \
  tests/test_m03_assessments.py modules/M03-functional-analysis-besov/tests/test_m03.py

JAX_ENABLE_X64=1 uv run --frozen marimo edit \
  modules/M03-functional-analysis-besov/workbooks/functional_analysis_besov_lab.py

uv run --frozen modules/M03-functional-analysis-besov/simulations/besov_regularity_audit.py --no-plot
```
