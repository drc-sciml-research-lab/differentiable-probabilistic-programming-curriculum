# M11 — Inverse Problems, Identifiability & Scientific Validation

- **Track(s):** `full_research`, `regularity_diagnostics` *(Track 3 bridge waives `M6` via `dpp_core.inference.prewrapped_sbi_harness`)*
- **Depth:** `7` · **Tier:** `applied_and_inverse` · **Hours:** `20–24 h`
- **Deliverable:** Amortized Equinox NPE / ABC inversion recovering $(\sigma, H, \alpha)$ with profile-likelihood ridge maps, SBC uniformity audits, and blind holdout recovery.

```bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v \
  tests/test_m11_assessments.py modules/M11-inverse-problems-identifiability/tests/test_m11.py

JAX_ENABLE_X64=1 uv run --frozen marimo edit \
  modules/M11-inverse-problems-identifiability/workbooks/inverse_problems_sbi_lab.py

uv run --frozen modules/M11-inverse-problems-identifiability/simulations/sbi_identifiability_audit.py --no-plot
```
