# M11 Calibrated Grading Exemplars

## Exemplar A — Gold Standard (1.00)
- Contrasts profile-likelihood ridge area before vs. after shuffle+FLOM summaries (`>3x` collapse).
- Trains Equinox `GaussianNPE` deterministically, passes SBC KS/chi2 uniformity and 90% CI coverage across all 3 parameters, and reports blind holdout MAE.
- Explicitly discusses misspecification outside the uniform prior box.

## Exemplar B — Subtly Flawed (0.55 — Fails Mastery Gate)
- Reports point-estimate MAE only without SBC rank histograms or empirical CI coverage.
- Uses `dfa_q2` alone and trusts the optimizer's arbitrary point along the `H - 1/alpha = const` ridge.
