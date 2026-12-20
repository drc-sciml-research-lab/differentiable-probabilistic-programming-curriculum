# M12 Capstone Paper Template — Fractional & Heavy-Tailed Neural Dynamics Engine

**Author:** *(Insert name)*  
**Commit / `figures_sha256` / Hardware:** *(Insert git SHA, full 64-char SHA-256 digest, CPU/GPU & XLA version)*

## 1. `convergence_and_stability_analysis`
Report unified `float64` verification metrics across `M2` (IFT vs. complex-step), `M4` (Prothero-Robinson explicit blowup vs. L-stable `Kvaerno3`), `M7` (GL FFT equivalence, custom-VJP gradcheck, Stynes graded L1 slope gain), and `M8` (coupled antithetic EM strong/weak orders).

## 2. `uncertainty_calibration`
Justify `jump_girsanov_guard` and smooth ECF/FLOM training at $\alpha < 2$, integrate `M6` SBC rank-uniformity and 90% CI coverage principles, and report offline Open Badges 3.0 dry-run status for `foundations_micro`, `applied_practitioner_sciml`, and `research_fellow` (`dual_capstone`).

## 3. `limitations_and_negative_results`
Document Mittag-Leffler series cancellation for large negative arguments, $O(N^2)$ history cost of naive Caputo L1, marginal-vs-multi-time identifiability blind spots, and moderate-stiffness `BacksolveAdjoint` behavior vs. extreme stiffness regimes.
