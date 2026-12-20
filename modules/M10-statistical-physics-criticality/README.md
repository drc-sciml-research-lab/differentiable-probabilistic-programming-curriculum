# M10 — Statistical Physics, Criticality & Neural Dynamics

- **Track(s):** `full_research`, `regularity_diagnostics` *(Track 3 bridge waives `M8` via `dpp_core.simulators.phantom_brain_wrapper`)*
- **Depth:** `6` · **Tier:** `applied_and_inverse` · **Hours:** `24–28 h`
- **Deliverable:** Criticality-tunable $(\sigma, \beta, \alpha)$ phantom-brain simulator with CSN power-law tests, Wilting–Priesemann MR subsampling correction, and M9+M10 mimicry audit.

```bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v \
  tests/test_m10_assessments.py modules/M10-statistical-physics-criticality/tests/test_m10.py

JAX_ENABLE_X64=1 uv run --frozen marimo edit \
  modules/M10-statistical-physics-criticality/workbooks/criticality_phantom_brain_lab.py

uv run --frozen modules/M10-statistical-physics-criticality/simulations/criticality_mimicry_benchmark.py --no-plot
```
