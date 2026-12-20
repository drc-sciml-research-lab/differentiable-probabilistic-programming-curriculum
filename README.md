# Differentiable & Probabilistic Programming for Fractional, Heavy-Tailed & Critical Dynamics

[![Validate Curriculum](https://img.shields.io/badge/DAG-6%2F6%20invariants-2ea44f)](curriculum/dag.yaml)
[![Code License](https://img.shields.io/badge/code-Apache--2.0-blue)](LICENSE-CODE)
[![Content License](https://img.shields.io/badge/content-CC%20BY--NC--SA%204.0-orange)](LICENSE-CONTENT)

A rigorous, local-first, research-grade course platform integrating **measure-theoretic and functional-analytic intuition**, **numerical stability & operator analysis**, **functionally pure JAX scientific computing**, and **heavy-tailed / fractional / critical neural dynamics**—designed for personal research mastery first and clean commercialisation readiness second.

> **Status:** `curriculum/dag.yaml` is **`active`**. All **14 modules (`M00`–`M13`)**, all **3 tracks** (including the unwaived **`full_research`** dual-capstone track), and all **4 Open Badges 3.0 certificate tiers** are implemented, unit-tested, linted, and browser-verified on CPU `float64`.

---

## Quick Start

Requires Python `3.10+` (`3.12` recommended) and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install locked CPU JAX, Equinox, Diffrax, NumPyro, BlackJAX, Marimo, ReportLab & dev tools
uv sync --extra lab --extra dev

# 2. Validate canonical DAG invariants, JSON sync drift, and validator test suite
make ci

# 3. Run all tests (DAG, scaffolder, dpp_core, dpp_cert, M09 numerical & assessment checks)
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v

# 4. Issue & offline-verify synthetic OB 3.0 bundles for all 4 certificate tiers
make cert-dry-run-all

# 5. Run the unwaived Full Research Track dual-capstone fellowship audit (M0-M13)
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen python scripts/run_full_research_audit.py --no-plot
JAX_ENABLE_X64=1 uv run --frozen marimo run workbooks/full_research_fellowship_lab.py

# 6. Launch the M09 golden exemplar interactive Marimo workbook
JAX_ENABLE_X64=1 uv run --frozen marimo edit modules/M09-lrd-heavy-tails-variance-trap/workbooks/variance_trap_lab.py
```

Linux GPU users can add the optional CUDA extra: `uv sync --extra lab --extra dev --extra cuda12`.

---

## Curriculum Overview (`curriculum/dag.yaml`)

14 modules (`M0`–`M13`) across 3 tracks and 4 Open Badges 3.0–compatible certificate tiers:

| Track | Modules | Estimated Hours | Certificate Tier |
| :--- | :--- | :---: | :--- |
| **`full_research`** | `M0`–`M11` + `M12` or `M13` *(or both)* | 278–338 h *(318–388 h dual)* | Research Fellow *(optional `dual_capstone`)* |
| **`sciml_modeling`** | `M0`, `M2`, `M4`, `M6`, `M7`, `M8`, `M12` | 146–180 h | Applied Practitioner — Differentiable SciML |
| **`regularity_diagnostics`** | `M0`, `M1`, `M3`, `M5`, `M9`, `M10`, `M11`, `M13` | 174–212 h | Applied Practitioner — Regularity & Criticality Diagnostics |
| *Milestone micro-credential* | `M0`–`M4` | 80–100 h | Foundations Micro-Credential |

Canonical source of truth: [`curriculum/dag.yaml`](curriculum/dag.yaml) → compiled mirror [`curriculum/dag.json`](curriculum/dag.json) (enforced by [`scripts/validate_dag.py`](scripts/validate_dag.py)).

---

## First-Pass Deliverables & Navigation

- **Audit & Gap Matrix:** [`docs/audit-and-gap-matrix.md`](docs/audit-and-gap-matrix.md) *(initial scaffold preserved in git commit `4ada454c`)*
- **Multi-Track Research Synthesis (Tracks A–D):** [`docs/research-synthesis.md`](docs/research-synthesis.md) & [`resources/bibliography.bib`](resources/bibliography.bib)
- **Curriculum & Assessment Blueprint (`M00`–`M13`):** [`docs/curriculum-blueprint.md`](docs/curriculum-blueprint.md)
- **Full Research Track Synthesis & Dual-Capstone Guide:** [`docs/full_research_track.md`](docs/full_research_track.md) · [`workbooks/full_research_fellowship_lab.py`](workbooks/full_research_fellowship_lab.py) · [`scripts/run_full_research_audit.py`](scripts/run_full_research_audit.py)
- **Verifiable Certificate Spec (OB 3.0 / W3C VC 2.0):** [`docs/certificate-spec.md`](docs/certificate-spec.md)
- **Architectural Decision Records:**
  - [`adr/0001-dag-manifest-single-source.md`](adr/0001-dag-manifest-single-source.md)
  - [`adr/0002-workbook-runtime-choice.md`](adr/0002-workbook-runtime-choice.md)
  - [`adr/0003-jax-precision-and-prng-policy.md`](adr/0003-jax-precision-and-prng-policy.md)
  - [`adr/0004-mvp-vs-commercial-boundary.md`](adr/0004-mvp-vs-commercial-boundary.md)
- **Active Modules (All 14 Modules `M00`–`M13` — Complete):**
  - **`M00` — Entry Diagnostic & Calibration:** [`modules/M00-entry-diagnostic/`](modules/M00-entry-diagnostic/) *(pure Python + NumPy; 12 MCQs → 36 misconceptions, `diagnostic_report.json` router)*
  - **`M01` — Measure, Integration & Lᵖ Foundations:** [`modules/M01-measure-lp-foundations/`](modules/M01-measure-lp-foundations/) *(float64 Gil-Pelaez / FFT CF inverter, Tonelli/layer-cake boundary)*
  - **`M02` — Functional-Pure Computing, JAX & Autodiff:** [`modules/M02-jax-autodiff/`](modules/M02-jax-autodiff/) *(Equinox damped fixed-point custom-VJP IFT solver, XLA recompilation benchmark)*
  - **`M03` — Functional Analysis, Operators & Regularity Spaces:** [`modules/M03-functional-analysis-besov/`](modules/M03-functional-analysis-besov/) *(periodic DWT, Parseval, Besov $B^s_{p,q}$ & Gagliardo $W^{s,p}$)*
  - **`M04` — Numerical Analysis, Stiff Solvers & Differentiable ODEs:** [`modules/M04-numerical-stiff-neural-odes/`](modules/M04-numerical-stiff-neural-odes/) *(Prothero–Robinson, Kvaerno3, Diffrax adjoint comparison)*
  - **`M05` — Stochastic Processes, Lévy/α-Stable Laws & LFSM:** [`modules/M05-stochastic-levy-lfsm/`](modules/M05-stochastic-levy-lfsm/) *(Nolan $S^0$ CMS + ECF GoF, Davies–Harte fBm, codifference, FLOM)*
  - **`M06` — Differentiable Probabilistic Programming & Inference:** [`modules/M06-probabilistic-programming-sbi/`](modules/M06-probabilistic-programming-sbi/) *(BlackJAX NUTS ergodicity, pathwise vs. REINFORCE ELBO, NumPyro SVI, tempered SMC, Equinox NPE SBC)*
  - **`M07` — Fractional Calculus, Memory Kernels & Spectral Methods:** [`modules/M07-fractional-calculus-spectral/`](modules/M07-fractional-calculus-spectral/) *(Mittag-Leffler, RL, GL Toeplitz-FFT custom VJP, Stynes graded-mesh Caputo L1)*
  - **`M08` — Neural SDEs, CDEs, Lévy-SDEs & Fractional Neural Models:** [`modules/M08-neural-sdes-levy-fnodes/`](modules/M08-neural-sdes-levy-fnodes/) *(coupled antithetic EM orders, `jump_girsanov_guard`, ECF/FLOM ablation)*
  - **`M09` — Golden Exemplar (LRD, Heavy Tails & Variance Trap):** [`modules/M09-lrd-heavy-tails-variance-trap/`](modules/M09-lrd-heavy-tails-variance-trap/)
  - **`M10` — Statistical Physics, Criticality & Neural Dynamics:** [`modules/M10-statistical-physics-criticality/`](modules/M10-statistical-physics-criticality/) *(phantom-brain simulator, CSN Vuong LLR, Wilting–Priesemann MR)*
  - **`M11` — Inverse Problems, Identifiability & Scientific Validation:** [`modules/M11-inverse-problems-identifiability/`](modules/M11-inverse-problems-identifiability/) *(Equinox NPE/ABC SBI harness, profile ridges, SBC)*
  - **`M12` — Capstone A (Fractional & Heavy-Tailed Neural Dynamics Engine):** [`modules/M12-capstone-neural-dynamics-engine/`](modules/M12-capstone-neural-dynamics-engine/) *(unified M2/M4/M7/M8 engine, deterministic `figures_sha256`, multi-tier OB 3.0 check)*
  - **`M13` — Capstone B (Dependency Atlas & Criticality Monograph):** [`modules/M13-capstone-dependency-atlas/`](modules/M13-capstone-dependency-atlas/) *(deterministic `atlas_sha256`, 6-regime blind audit, Track 3 OB 3.0 dry-run)*
- **Shared Core & Certificate Packages:** [`src/dpp_core/`](src/dpp_core/) and [`src/dpp_cert/`](src/dpp_cert/)

---

## Dual Licensing

- **Code** (`src/`, `scripts/`, `tests/`, `modules/*/labs/starter/`, `modules/*/simulations/`, `modules/*/tests/`, `Makefile`, CI workflows): **Apache-2.0** ([`LICENSE-CODE`](LICENSE-CODE)).
- **Content** (`docs/`, `adr/`, `modules/*/notes/`, `modules/*/assessments/`, `modules/*/mini_project/`, `resources/curated/`): **CC BY-NC-SA 4.0** ([`LICENSE-CONTENT`](LICENSE-CONTENT)). Commercial licensing inquiries: Neuryte Learning Ltd / DRC SciML Research Lab.
