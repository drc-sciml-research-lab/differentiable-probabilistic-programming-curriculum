# Phase 0 — Repository Audit & Gap Matrix

## 1. Grounded Upstream Inspection

Inspected repository: `https://github.com/drc-sciml-research-lab/differentiable-probabilistic-programming-curriculum.git`  
Audited commit: **`4ada454cb64dab608a3de2a3d68d897162298420`** (`2026-05-19`, *"Initial curriculum scaffold"*, preserved in git history rather than duplicated in the working tree).

### Key Audit Finding: Correction of Initial Assumption

The upstream repository was **not** a curated resource collection (0 external citations, 0 textbook/paper bibliographies, 0 external reference links). It was an empty 16-module curriculum metadata scaffold (`M01`–`M16`, 6 parts `P01`–`P06`, 16 weeks, `schema_version: 0.1.0`, maintainer `Neuryte Learning Ltd / Davian Chin`):

| Asset Group | Count | Inspected Contents |
| :--- | :---: | :--- |
| `notebooks/*.ipynb` | 16/16 | Identical 3-cell boilerplate stubs printing `jax.__version__` |
| `labs/M*/README.md` | 16/16 | Identical 5-step generic checklist with no code or datasets |
| `docs/modules/M*.md` | 16/16 | Metadata summary + identical 8-bullet lesson spine (974–1,243 bytes each) |
| `assessment/rubrics/*.yml` | 3 | High-level weighted criteria (`R01`–`R03`); zero scoring anchors, MCQs, short-answer items, or automated checks |
| `src/dpp_curriculum/` | 2 files | `__init__.py` and `paths.py` (`project_root()` only) |
| `tools/validate_curriculum.py` | 1 file | Checks schema shape, ID uniqueness, and path existence only (no acyclicity, depth, track closure, or hour rollups) |
| `tests/` | 1 file | Single smoke test invoking `validate_curriculum.py` |

## 2. Outdated, Redundant, or Defective Infrastructure Flagged

1. **Material for MkDocs (`mkdocs.yml` at commit `4ada454c`)** — Entered **maintenance mode on November 5, 2025** (final v9.7; security EOL May 5, 2027), superseded by Zensical; MkDocs 2.0 is a breaking rewrite. Replaced with **Quarto** (ADR-0002).
2. **`distrax` (`pyproject.toml`, `environment.yml` at commit `4ada454c`)** — Strained maintenance, open tail-gradient NaN bugs, and recurring `jax>=0.7` breakage. Removed in favor of `numpyro.distributions` (ADR-0003).
3. **Unpinned multi-manifest deps (`requirements.txt`, `environment.yml`, `pyproject.toml`)** — Redundant and non-deterministic (no lockfile). Consolidated into `pyproject.toml` + `uv.lock` with CPU default and optional `cuda12` extra.
4. **Weak DAG validation (`tools/validate_curriculum.py` at commit `4ada454c`)** — No cycle detection, depth invariant, closed-track checks, or rollup verification. Replaced with `scripts/validate_dag.py` enforcing 6/6 invariants (ADR-0001).
5. **Single `MIT` license (`LICENSE` at commit `4ada454c`)** — Leaves no commercial boundary for prose, assessments, or solution banks. Replaced with dual `LICENSE-CODE` (Apache-2.0) and `LICENSE-CONTENT` (CC BY-NC-SA 4.0) (ADR-0004).

## 3. Quantitative Keyword & Domain Gap Matrix

Measured directly against upstream `curriculum/index.yml` at commit `4ada454c` (19,394 bytes):

| Target Domain / Research Skill | Upstream `index.yml` Keyword Hits | Legacy Evidence | Gap Severity | Target Module(s) |
| :--- | :---: | :--- | :---: | :--- |
| Measure Theory, $L^p$ & Moment Boundaries ($p < \alpha$) | `measure`: 0, `flom`: 0 | Absent | **Critical** | `M1` |
| Functional-Pure JAX, Custom VJPs & Implicit Diff | `implicit`: 0 | Stub metadata only (`M02`–`M04`) | **High** | `M2` |
| Functional Analysis, Besov/Sobolev & Quasi-Banach ($p < 1$) | `sobolev`: 0, `besov`: 0, `wavelet`: 0 | Absent | **Critical** | `M3` |
| Numerical Stability, Stiff ODEs & Adjoint Pathology | `stiff`: 0, `adjoint`: 2 | Metadata mention only (`M15`) | **Critical** | `M4` |
| $\alpha$-Stable Laws, Nolan $S^0$, Lévy & LFSM | `levy`: 0, `stable`: 0, `lfsm`: 0, `hurst`: 0, `heavy`: 1 | Mention of Student-t mixture in `C03` only | **Critical** | `M5` |
| PPL, BlackJAX, SBI, SBC & Heavy-Tail Ergodicity | `blackjax`: 1, `sbc`: 0, `sbi`: 0 | NumPyro/ArviZ metadata; no SBC/SBI labs | **High** | `M6`, `M11` |
| Fractional Calculus (RL/Caputo/GL, Graded L1, FFT/SOE) | `fractional`: 0, `caputo`: 0 | Absent | **Critical** | `M7` |
| Neural SDEs/CDEs, Lévy-SDEs & Fractional NDEs | `sde`: 0, `cde`: 0 (`diffrax`: 4, `equinox`: 4) | Metadata stub (`M15`), zero code | **Critical** | `M8` |
| LRD, Heavy Tails & The Variance Trap (MF-DFA Crossover) | `mf-dfa`: 0, `dfa`: 0 | Absent | **Critical** | **`M9` (Golden Exemplar)** |
| Statistical Physics, Criticality, Mimicry & Subsampling | `critical`: 0, `avalanche`: 0 | Absent | **Critical** | `M10` |
| Inverse Problems, Identifiability & Blind Recovery Audits | — | Generic exponential decay stub (`M14`) | **High** | `M11`, `M12`, `M13` |
| Diagnostic MCQs, PRIMM Workbooks & Automated Grading | — | 0 MCQs, 0 pytest lab checks | **Critical** | Platform-wide |
| Verifiable Open Badges 3.0 Credentials & Commercial Boundary | — | Absent | **Critical** | `src/dpp_cert/`, dual license |
