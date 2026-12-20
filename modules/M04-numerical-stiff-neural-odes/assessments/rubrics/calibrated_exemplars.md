# M4 Calibrated Grading Exemplars

## Exemplar A — Gold Standard (1.00)
- Demonstrates Prothero–Robinson blowup for explicit `Euler` vs `< 1e-3` error for L-stable `Kvaerno3`.
- Verifies empirical log-log slopes (`Euler ~ 1.0`, `Heun ~ 2.0`, `Kvaerno3 ~ 3.0`) in `float64`.
- Contrasts `RecursiveCheckpointAdjoint` (`bias < 1e-5`), `BacksolveAdjoint`, and `ImplicitAdjoint` cleanly against closed-form derivatives.

## Exemplar B — Subtly Flawed (0.55 — Fails Mastery Gate)
- Runs convergence checks in `float32`, reporting wrong slope `~1.8` for `Kvaerno3`.
- Defaults to `BacksolveAdjoint()` on stiff dynamics without measuring gradient bias against analytic truth.
