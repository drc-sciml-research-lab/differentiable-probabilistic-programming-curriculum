# ADR-0002: Interactive Workbook & Publishing Runtime Choice (Marimo + Quarto)

- **Status:** Accepted
- **Date:** 2026-12-20
- **Deciders:** Davian Chin / DRC SciML Research Lab

## Context

The legacy repository used **Jupyter `.ipynb` stubs** and **Material for MkDocs** (`mkdocs.yml`). Multi-track research (Tracks C & D) uncovered three critical defects with continuing on that stack:

1. **Material for MkDocs entered maintenance mode on November 5, 2025** (final v9.7; security EOL May 5, 2027), superseded by Zensical; MkDocs 2.0 is a breaking rewrite.
2. **Jupyter `.ipynb` notebooks suffer severe reproducibility and pedagogical failures:** Pimentel et al. (2019, MSR) showed only ~4% of >1.4M GitHub notebooks reproduced identical outputs on re-execution due to hidden kernel state and out-of-order execution. In STEM education, passive `Shift+Enter` execution drives the illusion of competence (Chi & Wylie, 2014; Deslauriers et al., 2019: active learning lifts actual test performance +0.46 SD while *lowering* feeling of learning -0.56 SD).
3. **Browser WASM cannot run production JAX/XLA:** Standard Pyodide and Marimo WASM support NumPy/SciPy micro-simulations only; XLA's C++/Bazel toolchain lacks standard Pyodide/WASM wheel support (experimental `emscripten-forge` builds remain unsuitable for production due to multi-tens-of-MB payloads, single-thread CPU limits, and non-PyPI channels).

## Decision

1. **Retire Material for MkDocs** from active development (initial config preserved in git commit `4ada454c`).
2. **Adopt Quarto (`docs/_quarto.yml`)** for written course guides, module notes, bibliography/citation management (`resources/bibliography.bib`), numbered equations/cross-references, and Typst/LaTeX PDF generation (with optional `quarto-marimo` WASM islands for pure-NumPy visual widgets in Phase 2+).
3. **Adopt Marimo (`.py`)** for all interactive workbooks (`modules/Mxx/workbooks/*.py`):
   - Pure Python files produce clean Git diffs and run directly in CI (`pytest` compatible on pure cells).
   - Reactive DAG execution eliminates hidden kernel state and out-of-order execution bugs.
   - Built-in UI elements (`mo.ui.dropdown`, `mo.ui.slider`, `mo.ui.run_button`, `mo.stop`) enable **PRIMM** (*Predict → Run → Investigate → Modify → Make*) gates and **Productive Failure → Consolidation** flows natively.
4. **Mandatory Marimo × JAX Reactivity Contract:** To prevent unintended XLA retracing storms, runaway MCMC chains on slider drags, and async-dispatch timing bugs:
   - Compiled `@jax.jit` kernels live in pure functions under `src/dpp_core/` (explicit array/scalar args, never closing over reactive notebook globals).
   - Expensive sweeps, simulations, and MCMC calls are gated behind `mo.ui.run_button` + `mo.stop(not btn.value, ...)`.
   - Heavy workbooks default to lazy execution (`Runtime > On Cell Change = "lazy"`).
   - Compute cells call `jax.block_until_ready(...)` before reading timing or rendering diagnostic summaries.
5. **Local-First Native Execution (`uv`) + Optional Pure-NumPy WASM Simulations:** All JAX/Equinox/Diffrax/NumPyro labs run natively on CPU (or optional Linux CUDA) via `uv sync --extra lab --extra dev`. Standalone conceptual simulations (`simulations/*.py`) include PEP 723 inline metadata (`# /// script`) so they run standalone via `uv run` and may optionally export to Marimo WASM if restricted to NumPy/SciPy.

## Consequences

- **Positive:** Eliminates hidden notebook state, unifies clean diffs with scientific publishing (BibTeX + equations + PDF), avoids investing in maintenance-mode MkDocs Material, and prevents Marimo×JAX retracing hazards by convention.
- **Trade-off:** Learners install `uv` locally (zero browser-only JAX in Phase 1). Hosted cloud workspaces (Modal/E2B/Codespaces) are deferred to Phase 2+ (see ADR-0004).
- **Alternatives Considered:**
  - *Jupyter Book v2 (`mystmd`):* Strong scientific web reading/hover cross-refs, but introduces a Node.js build dependency and has less flexible multi-format PDF/slide publishing than Quarto.
  - *JupyterLab + Jupytext:* Ubiquitous, but preserves imperative hidden state and requires extra sync discipline. Offered only if institutional B2B clients explicitly require `.ipynb` in Phase 2+.
