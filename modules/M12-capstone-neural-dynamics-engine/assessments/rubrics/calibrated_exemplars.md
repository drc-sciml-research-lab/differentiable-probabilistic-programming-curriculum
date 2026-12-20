# Calibrated Rubric Exemplars — M12 Capstone A

## Score 3 (Exemplary — Panel Pass >= 0.85)
- Unified `FractionalLevyEngine` cleanly passes `run_gradient_and_stability_suite` (`all_passed=True`) with exact float64 tolerances across M2, M4, M7, and M8.
- Two independent calls to `generate_reproducible_paper_figures` yield bit-identical 64-character `figures_sha256` digests.
- Offline OB 3.0 verification passes `foundations_micro`, `applied_practitioner_sciml`, and `research_fellow` (showing `dual_capstone` endorsement when `M13` is included).
- All three mandatory paper sections (`convergence_and_stability_analysis`, `uncertainty_calibration`, `limitations_and_negative_results`) present candid quantitative analysis.

## Score 2 (Proficient — Minor Revisions)
- Code and checksums reproduce cleanly, but panel review requests deeper discussion of multi-time identifiability or $O(N^2)$ Caputo L1 scaling.

## Score 1 (Developing)
- Missing negative controls, truncated SHA-256 hashes, or incomplete `uncertainty_calibration`.

## Score 0 (Insufficient)
- Fails `test_m12.py`, breaks `dpp_core.__init__` purity, or omits OB 3.0 schema verification.
