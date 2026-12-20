# M9 — Long-Range Dependence, Heavy Tails & The Variance Trap *(Golden Exemplar)*

| Field | Value |
| :--- | :--- |
| **Directory** | `M09-lrd-heavy-tails-variance-trap` |
| **Depth / Tier** | Depth `4` / `convergence` |
| **Estimated Hours** | 22–26 hrs |
| **Tracks** | `full_research`, `regularity_diagnostics` |
| **Hard Prerequisites** | `M5` (Stochastic Processes, Lévy/$\alpha$-Stable Laws & LFSM) |
| **Theory Gate** | `mfdfa_heavy_tail_crossover: h(q) = H - 1/alpha + 1/q for q > alpha` |
| **Stack** | `jax`, `equinox` (`float64`, typed `jax.random.key`, Nolan $S^0$) |

## Why This Module Is the Golden Exemplar

Standard empirical time-series workflows (in EEG/MEG neuroscience, biophysics, finance, and climate) routinely report Hurst exponents $\hat{H}$ using classical $L^2$ DFA ($q=2$), R/S, or periodogram slopes—**implicitly assuming finite variance ($\alpha = 2$)**. Under infinite-variance $\alpha$-stable increments ($\alpha < 2$), those estimators confuse heavy tails with long memory and fabricate spurious multifractality. This module demonstrates the full curriculum loop:

1. **Rigorous Notes & Proofs** ([`notes/`](notes/)) — derivations of moment boundaries, the exact MF-DFA crossover, Besov/FLOM remedies, and numerical failure modes.
2. **Productive-Failure + PRIMM Marimo Workbook** ([`workbooks/variance_trap_lab.py`](workbooks/variance_trap_lab.py)) — forces learners to predict before running, hit the variance trap directly, and consolidate with interactive pure-JAX explorers.
3. **Standalone PEP 723 Sweep** ([`simulations/crossover_sweep.py`](simulations/crossover_sweep.py)) — zero-venv reproducible verification table/plot of empirical $\hat{h}(q)$ vs. theory.
4. **Distractor-Mapped Assessments & Calibrated Exemplars** ([`assessments/`](assessments/)) — 8 MCQs mapped to 24 named misconceptions, 4 derivation/spot-the-flaw prompts, and gold vs. subtly-flawed rubric exemplars.
5. **Executable Starter Lab & Tests** ([`labs/starter/lab_stub.py`](labs/starter/lab_stub.py), [`tests/test_m09.py`](tests/test_m09.py)) — CPU `float64` pytest suite verifying unbiased fGn recovery, false-LRD flagging, LFSM crossover, `db3` trend invariance, finite AD gradients at $\alpha < 2$, and deterministic grid checksums.
6. **CURE-Aligned Mini-Project** ([`mini_project/`](mini_project/)) — 2D $(H, \alpha)$ contamination benchmark heatmap & technical report.

## Quick Run

```bash
# Run M09 automated reference verification (CPU float64)
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v modules/M09-lrd-heavy-tails-variance-trap/tests/test_m09.py

# Run standalone crossover sweep table
uv run --frozen python modules/M09-lrd-heavy-tails-variance-trap/simulations/crossover_sweep.py --no-plot

# Launch interactive Marimo workbook
JAX_ENABLE_X64=1 uv run --frozen marimo edit modules/M09-lrd-heavy-tails-variance-trap/workbooks/variance_trap_lab.py
```
