# M0 — Entry Diagnostic & Calibration

| Field | Value |
| :--- | :--- |
| **Directory** | `M00-entry-diagnostic` |
| **Depth / Tier** | Depth `0` / `entry` (DAG root) |
| **Estimated Hours** | 2–4 hrs |
| **Tracks** | `full_research`, `sciml_modeling`, `regularity_diagnostics` |
| **Hard Prerequisites** | None |
| **Deliverable** | `diagnostic_report.json` routing profile (`M1`, `M2`, or `M1+M2`) |
| **Stack** | `python`, `numpy` *(zero JAX required)* |

## Diagnostic Strands (12 MCQs → 36 Named Misconceptions)

| Strand | Objective | Items | Remediation Target |
| :--- | :---: | :---: | :--- |
| **Analysis & Improper Integrals** | `M0-LO1` | `M0-MCQ-001`–`003` | **`M1`** (Measure & $L^p$ Foundations) |
| **Linear Algebra & Conditioning** | `M0-LO2` | `M0-MCQ-004`–`006` | **`M2`** (JAX, AD & Numerical Hygiene) |
| **Probability & Tail Intuition** | `M0-LO3` | `M0-MCQ-007`–`009` | **`M1`** (Measure & $L^p$ Foundations) |
| **Python / NumPy & Functional Hygiene** | `M0-LO4` | `M0-MCQ-010`–`012` | **`M2`** (JAX, AD & Numerical Hygiene) |

- **Pass gate (`curriculum/dag.yaml`):** MCQ score `>= 0.75` (`>= 9/12`) + both coding checks passing (`array_broadcasting`, `eigendecomposition_sanity`) + `diagnostic_report.json` generated.
- **Expertise-reversal policy:** Scoring `>= 0.85` on all four strands marks `reading_bypass_eligible: true`, waiving selected foundational reading blocks while keeping downstream module mastery gates mandatory.

## Quick Run

```bash
# Run M00 automated reference verification (pure Python + NumPy)
uv run --frozen pytest -v modules/M00-entry-diagnostic/tests/test_m00.py tests/test_m00_assessments.py

# Run standalone numerical traps calibration script
uv run --frozen python modules/M00-entry-diagnostic/simulations/calibration_traps.py --no-plot

# Launch interactive Marimo diagnostic workbook
uv run --frozen marimo edit modules/M00-entry-diagnostic/workbooks/entry_diagnostic_lab.py
```
