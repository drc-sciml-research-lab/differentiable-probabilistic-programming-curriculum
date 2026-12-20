# Differentiable & Probabilistic Programming for Fractional, Heavy-Tailed & Critical Dynamics

[![Validate Curriculum](https://img.shields.io/badge/DAG-6%2F6%20invariants-2ea44f)](curriculum/dag.yaml)
[![Code License](https://img.shields.io/badge/code-Apache--2.0-blue)](LICENSE-CODE)
[![Content License](https://img.shields.io/badge/content-CC%20BY--NC--SA%204.0-orange)](LICENSE-CONTENT)

A rigorous, local-first, research-grade course platform integrating **measure-theoretic and functional-analytic intuition**, **numerical stability & operator analysis**, **functionally pure JAX scientific computing**, and **heavy-tailed / fractional / critical neural dynamics**—designed for personal research mastery first and clean commercialisation readiness second.

> **Status:** The complete **Regularity & Criticality Diagnostics Track** (`M00, M01, M03, M05, M09, M10, M11, M13` · 174–212 h) is implemented, unit-tested, and browser-verified on CPU `float64`. Remaining SciML-track modules (`M02, M04, M06, M07, M08, M12`) are specified in the blueprint and ready to scaffold with `make scaffold-module`.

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

# 4. Issue & offline-verify a synthetic Foundations Micro-Credential (OB 3.0 JSON-LD + PDF)
uv run --frozen python scripts/verify_certificate.py --dry-run-issue --dag curriculum/dag.json

# 5. Launch the M09 golden exemplar interactive Marimo workbook
JAX_ENABLE_X64=1 uv run --frozen marimo edit modules/M09-lrd-heavy-tails-variance-trap/workbooks/variance_trap_lab.py

# 6. Scaffold another module skeleton from curriculum/dag.yaml (dry-run preview)
make scaffold-module ID=M5 DRY_RUN=1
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
- **Verifiable Certificate Spec (OB 3.0 / W3C VC 2.0):** [`docs/certificate-spec.md`](docs/certificate-spec.md)
- **Architectural Decision Records:**
  - [`adr/0001-dag-manifest-single-source.md`](adr/0001-dag-manifest-single-source.md)
  - [`adr/0002-workbook-runtime-choice.md`](adr/0002-workbook-runtime-choice.md)
  - [`adr/0003-jax-precision-and-prng-policy.md`](adr/0003-jax-precision-and-prng-policy.md)
  - [`adr/0004-mvp-vs-commercial-boundary.md`](adr/0004-mvp-vs-commercial-boundary.md)
- **Active Modules (Regularity & Criticality Diagnostics Track — Complete):**
  - **`M00` — Entry Diagnostic & Calibration:** [`modules/M00-entry-diagnostic/`](modules/M00-entry-diagnostic/) *(pure Python + NumPy; 12 MCQs → 36 misconceptions, `diagnostic_report.json` router)*
  - **`M01` — Measure, Integration & Lᵖ Foundations:** [`modules/M01-measure-lp-foundations/`](modules/M01-measure-lp-foundations/) *(float64 Gil-Pelaez / FFT CF inverter, Tonelli/layer-cake boundary)*
  - **`M03` — Functional Analysis, Operators & Regularity Spaces:** [`modules/M03-functional-analysis-besov/`](modules/M03-functional-analysis-besov/) *(periodic DWT, Parseval, Besov $B^s_{p,q}$ & Gagliardo $W^{s,p}$)*
  - **`M05` — Stochastic Processes, Lévy/α-Stable Laws & LFSM:** [`modules/M05-stochastic-levy-lfsm/`](modules/M05-stochastic-levy-lfsm/) *(Nolan $S^0$ CMS + ECF GoF, Davies–Harte fBm, codifference, FLOM)*
  - **`M09` — Golden Exemplar (LRD, Heavy Tails & Variance Trap):** [`modules/M09-lrd-heavy-tails-variance-trap/`](modules/M09-lrd-heavy-tails-variance-trap/)
  - **`M10` — Statistical Physics, Criticality & Neural Dynamics:** [`modules/M10-statistical-physics-criticality/`](modules/M10-statistical-physics-criticality/) *(phantom-brain simulator, CSN Vuong LLR, Wilting–Priesemann MR)*
  - **`M11` — Inverse Problems, Identifiability & Scientific Validation:** [`modules/M11-inverse-problems-identifiability/`](modules/M11-inverse-problems-identifiability/) *(Equinox NPE/ABC SBI harness, profile ridges, SBC)*
  - **`M13` — Capstone B (Dependency Atlas & Criticality Monograph):** [`modules/M13-capstone-dependency-atlas/`](modules/M13-capstone-dependency-atlas/) *(deterministic `atlas_sha256`, 6-regime blind audit, Track 3 OB 3.0 dry-run)*
- **Shared Core & Certificate Packages:** [`src/dpp_core/`](src/dpp_core/) and [`src/dpp_cert/`](src/dpp_cert/)

---

## Dual Licensing

- **Code** (`src/`, `scripts/`, `tests/`, `modules/*/labs/starter/`, `modules/*/simulations/`, `modules/*/tests/`, `Makefile`, CI workflows): **Apache-2.0** ([`LICENSE-CODE`](LICENSE-CODE)).
- **Content** (`docs/`, `adr/`, `modules/*/notes/`, `modules/*/assessments/`, `modules/*/mini_project/`, `resources/curated/`): **CC BY-NC-SA 4.0** ([`LICENSE-CONTENT`](LICENSE-CONTENT)). Commercial licensing inquiries: Neuryte Learning Ltd / DRC SciML Research Lab.
