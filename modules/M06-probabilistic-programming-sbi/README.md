# M6 — Differentiable Probabilistic Programming & Inference

- **Track(s):** `full_research`, `sciml_modeling` *(Track 2 primer waives `M5` via `notes/00-m5-alpha-stable-quickstart.md`)*
- **Depth:** `4` · **Tier:** `core_theory` · **Hours:** `22–26 h`
- **Deliverable:** NumPyro + BlackJAX + tempered SMC + Equinox NPE benchmark across light- vs. heavy-tailed targets with ELBO variance checks and SBC histograms.

```bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v \
  tests/test_m06_assessments.py modules/M06-probabilistic-programming-sbi/tests/test_m06.py

JAX_ENABLE_X64=1 uv run --frozen marimo edit \
  modules/M06-probabilistic-programming-sbi/workbooks/probabilistic_programming_sbi_lab.py

uv run --frozen modules/M06-probabilistic-programming-sbi/simulations/ppl_inference_benchmark.py --no-plot
```
