# M5 — Stochastic Processes, Lévy/$\alpha$-Stable Laws & LFSM

- **Track(s):** `full_research`, `regularity_diagnostics`
- **Depth:** `3` · **Tier:** `core_theory` · **Hours:** `24–28 h`
- **Prerequisites:** `M3`
- **Theory Gates:** `sample_path_regularity_s_lt_H_under_p_lt_alpha`, `flom_and_codifference_well_posedness`
- **Deliverable:** Pure-JAX Davies–Harte fBm, Nolan $S^0$ Chambers–Mallows–Stuck $\alpha$-stable sampler, and FFT-based LFSM generator.

```bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v \
  tests/test_m05_assessments.py modules/M05-stochastic-levy-lfsm/tests/test_m05.py

JAX_ENABLE_X64=1 uv run --frozen marimo edit \
  modules/M05-stochastic-levy-lfsm/workbooks/stochastic_levy_lfsm_lab.py

uv run --frozen modules/M05-stochastic-levy-lfsm/simulations/levy_lfsm_benchmark.py --no-plot
```
