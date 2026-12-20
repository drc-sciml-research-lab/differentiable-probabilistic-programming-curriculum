# M13 Calibrated Capstone Exemplars

## Exemplar A — Gold Standard (1.00 — Passes Capstone Defense)
- Contains all three mandatory sections (`moment_and_regularity_regime_map`, `identifiability_and_mimicry_audit`, `limitations_and_negative_results`).
- Reproduces identical `atlas_sha256` across runs, scores `>= 5/6` (target `6/6`) on label-free blind recovery, passes all CI suites, and dry-run validates `applied_practitioner_diagnostics` OB 3.0 JSON-LD + PDF.
- Explicitly audits estimator breakdown for `alpha <= 1.2`, trended/outlier contamination, and prior-boundary NPE misspecification.

## Exemplar B — Subtly Flawed (0.62 — Fails 0.85 Capstone Bar)
- Leaks ground-truth `alpha` into the "blind" regime classifier.
- Omits `limitations_and_negative_results` and fails to compare against the independent/panel review rubric.
