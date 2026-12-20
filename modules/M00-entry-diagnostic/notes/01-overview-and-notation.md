# 01 — Overview, Routing Logic & Canonical Notation

## Purpose of `M0`

Before diving into measure-theoretic $L^p$ spaces (`M1`) or pure-JAX automatic differentiation (`M2`), `M0` serves two evidence-based purposes (Track C: Kalyuga et al., 2003; Sadler, 1998; Kizilcec et al., 2017):

1. **Targeted Misconception Diagnosis:** Every wrong MCQ option maps to a named misconception (`M0-MISC-01`–`M0-MISC-36`) with remediation feedback—exposing hidden gaps in improper integrals, matrix conditioning, infinite-moment probability, or NumPy broadcasting *before* they masquerade as "JAX bugs."
2. **Expertise-Reversal Routing & SRL Contract:** Experienced researchers who already hold strong schemas bypass redundant introductory reading blocks without skipping downstream mastery gates, and every learner commits to a track and weekly cadence inside `diagnostic_report.json`.

## Routing Rules (`src/dpp_core/diagnostic.py`)

| Condition | `recommended_entry` | Interpretation |
| :--- | :--- | :--- |
| `gate_passed` & all 4 strands $\ge 0.85$ | `M1+M2 (reading-bypass eligible)` | Skip introductory reading blocks; proceed directly to labs/proofs |
| `analysis` or `probability` $< 0.75$ only | `M1` | Strengthen integration, Jacobians, and moment boundaries first |
| `linear_algebra` or `python_numpy` $< 0.75$ only | `M2` | Strengthen conditioning, `eigh`, broadcasting, and pure-function style first |
| Both groups weak, or balanced $0.75\text{–}0.84$ | `M1+M2` | Follow both depth-1 foundations in parallel or track order |

> **Bypass Boundary (from `curriculum/dag.yaml`):** `M0` diagnostic may waive **selected reading blocks only**; module mastery gates remain mandatory for certification unless formally challenged via `M0` + lab submission.

## Track Orientation

- **`full_research`** (278–338 h single capstone): `M0` → `M1` & `M2` → full theory-to-code arc through `M12` and/or `M13`.
- **`sciml_modeling`** (146–180 h): `M0` → `M2` → `M4` → `M6`/`M7` → `M8` → `M12` (optional primers: `M1`, `M5`).
- **`regularity_diagnostics`** (174–212 h): `M0` → `M1` → `M3` → `M5` → `M9` → `M10` → `M11` → `M13`.
