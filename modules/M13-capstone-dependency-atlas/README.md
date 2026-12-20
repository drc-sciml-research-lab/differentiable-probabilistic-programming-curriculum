# M13 — Capstone B: Dependency Atlas & Criticality Regime Monograph

- **Track(s):** `full_research`, `regularity_diagnostics`
- **Depth:** `8` · **Tier:** `capstone` · **Hours:** `40–50 h`
- **Prerequisites:** `M11` *(recommended priors: `M9`, `M10`)*
- **Required Reviews:** `self_audit`, `independent_or_panel_rubric_review` (`min_weighted_score: 0.85`)
- **Required Monograph Sections:** `moment_and_regularity_regime_map`, `identifiability_and_mimicry_audit`, `limitations_and_negative_results`

```bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v \
  tests/test_m13_assessments.py modules/M13-capstone-dependency-atlas/tests/test_m13.py

JAX_ENABLE_X64=1 uv run --frozen marimo edit \
  modules/M13-capstone-dependency-atlas/workbooks/dependency_atlas_monograph_lab.py

uv run --frozen modules/M13-capstone-dependency-atlas/simulations/build_atlas_monograph.py --no-plot
```
