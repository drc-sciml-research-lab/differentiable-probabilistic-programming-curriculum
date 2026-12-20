# Curriculum & Assessment Blueprint (`M0`–`M13`)

Generated strictly aligned to **`curriculum/dag.yaml`** (`schema_version: 1.0.0`, `curriculum_id: drc-dpp-sciml-v1`).

## 1. Entry Diagnostics & Pathway Routing

`M0` (2–4 h) administers a distractor-mapped diagnostic covering calculus, linear algebra, probability, and NumPy array semantics (`mcq_min_score: 0.75`, coding checks: `array_broadcasting`, `eigendecomposition_sanity`).

- **Expertise-reversal policy:** Passing `M0` unlocks **reading-block bypasses** on foundational prose and collapsed worked derivations; module mastery gates remain mandatory for certification unless formally challenged via `M0` + lab submission.
- **Three validated tracks** (subgraph closure enforced by `I3_CLOSED_TRACK`):
  1. **`full_research`** (278–338 h single capstone; 318–388 h dual capstone): `M0`–`M11` + `M12` and/or `M13`.
  2. **`sciml_modeling`** (146–180 h): `M0`, `M2`, `M4`, `M6`, `M7`, `M8`, `M12` *(optional primers: `M1`, `M5`; `M5` waived via quickstart primers, `M11` replaced by `M6`, `M8`)*.
  3. **`regularity_diagnostics`** (174–212 h): `M0`, `M1`, `M3`, `M5`, `M9`, `M10`, `M11`, `M13` *(`M8` waived via `dpp_core.simulators.phantom_brain_wrapper`; `M6` waived via `dpp_core.inference.prewrapped_sbi_harness`)*.

## 2. Module Specifications (Measurable Outcomes & Pedagogy)

| ID | Depth | Tier | Hours | Hard Prereqs | Primary Measurable Outcomes (Bloom Verbs) | Pedagogy Mode | Automated Gate / Deliverable |
| :--- | :---: | :--- | :---: | :--- | :--- | :--- | :--- |
| **`M0`** | 0 | `entry` | 2–4 | — | **Diagnose** prerequisite gaps in linear algebra, probability & NumPy; **route** into `M1`, `M2`, or both | Diagnostic MCQ + PRIMM | `diagnostic_report.json` (`array_broadcasting`, `eigendecomposition_sanity`) |
| **`M1`** | 1 | `foundations` | 18–22 | `M0` | **Prove** moment divergence for $p \ge \alpha$ via layer-cake integration; **implement** float64 Gil-Pelaez / FFT CF inverter (Cauchy vs. Gaussian) | Worked Example + Fading | `cf_inversion_accuracy_tol`, `tail_exponent_sanity`, `float64_guard` |
| **`M2`** | 1 | `foundations` | 16–20 | `M0` | **Construct** pure Equinox fixed-point solver with custom VJP (IFT); **benchmark** XLA recompilation & PRNG determinism | Worked Example + PF (finite-diff cost) | `custom_vjp_vs_complex_step_gradcheck`, `jit_recompilation_count`, `prng_determinism` |
| **`M3`** | 2 | `foundations` | 24–30 | `M1` | **Characterize** quasi-Banach geometry ($p < 1$) and wavelet Besov equivalence; **estimate** $B^s_{p,q}$ & $W^{s,p}$ norms via `lax.conv_general_dilated` | Worked Example + Fading | `weierstrass_regularity_slope`, `piecewise_smooth_norm_bound`, `parseval_l2_sanity` |
| **`M4`** | 2 | `foundations` | 20–24 | `M2` *(coreq `M3`)* | **Contrast** `BacksolveAdjoint`, `RecursiveCheckpointAdjoint`, and `ImplicitAdjoint` on stiff ODE bias/memory; **verify** A-/L-stability | PF (backsolve blowup) + Consolidation | `convergence_order_verification`, `adjoint_gradient_bias_bound`, `stiff_stability_regime` |
| **`M5`** | 3 | `core_theory` | 24–28 | `M3` | **Prove** LFSM Gagliardo finiteness iff $s < H, p < \alpha$; **implement** Davies–Harte fBm, Nolan $S^0$ CMS sampler & FFT-LFSM | Worked Example + Fading | `cms_ks_or_ecf_gof`, `fbm_covariance_exactness`, `flom_stability_vs_divergence` |
| **`M6`** | 4 | `core_theory` | 22–26 | `M2`, `M5` | **Evaluate** NUTS, SMC, SVI & JAX-native SBI on light- vs. heavy-tailed hierarchical models; **audit** ergodicity ($\beta \in [1,2]$) & SBC uniformity | PF (funnel/tail stick) + PRIMM | `sbc_uniformity_check`, `heavy_tail_ergodicity_diagnostic`, `elbo_gradient_estimator_check` |
| **`M7`** | 4 | `core_theory` | 22–28 | `M4`, `M5` | **Derive** GL decay & Toeplitz-FFT / SOE complexity; **implement** RL, Caputo graded-L1, and GL operators with custom VJP | Worked Example + Fading | `mittag_leffler_exact_recovery`, `fft_vs_direct_o_n2_equivalence`, `custom_vjp_gradcheck`, `initial_singularity_order_report` |
| **`M8`** | 5 | `convergence` | 24–28 | `M7` *(rec `M6`)* | **Compare** Neural SDE, Lévy-SDE & Caputo fNODE on anomalous diffusion; **guard** jump adjoints & ECF/FLOM losses | CURE Mini-Project + PRIMM | `strong_weak_order_sanity`, `jump_girsanov_guard`, `ecf_flom_loss_finite_grad_alpha_lt_2` |
| **`M9`** ⭐ | 4 | `convergence` | 22–26 | `M5` | **Derive** MF-DFA crossover $h(q) = H - 1/\alpha + 1/q$ ($q > \alpha$); **diagnose** false LRD via shuffle; **benchmark** classical vs. `db3` wavelet & Besov/FLOM estimators | **PF + PRIMM + Fading (Golden Exemplar)** | `fgn_unbiased_recovery`, `iid_alpha_stable_false_lrd_flag`, `reproducible_grid_checksum` |
| **`M10`** | 6 | `applied_and_inverse` | 24–28 | `M8`, `M9` | **Construct** $(\sigma, \beta, \alpha)$ phantom-brain criticality simulator; **falsify** power-law mimicry via CSN tests & subsampling audits | CURE Mini-Project + PF | `branching_critical_point_sanity`, `csn_null_rejection_test`, `subsampling_bias_reproduction` |
| **`M11`** | 7 | `applied_and_inverse` | 20–24 | `M6`, `M10` | **Invert** $(\sigma, H, \alpha)$ from noisy synthetic neural recordings via Bayesian/SBI inference; **map** non-identifiability ridges | CURE Mini-Project | `sbc_coverage_gate`, `profile_likelihood_ridge_check`, `blind_holdout_recovery` |
| **`M12`** | 8 | `capstone` | 40–50 | `M11` *(rec `M8`)* | **Author & verify** open-source JAX fNODE/fSDE or Lévy-SDE engine + 6–8 page technical paper with uncertainty & limitation audit | CURE Capstone + Calibrated Self/Panel Review | `full_ci_pass`, `reproducible_paper_figures`, `gradient_and_stability_suite` |
| **`M13`** | 8 | `capstone` | 40–50 | `M11` *(rec `M9`, `M10`)* | **Synthesize** Dependency Atlas & Criticality Regime Monograph benchmarking classical, wavelet, Besov/FLOM & neural estimators | CURE Capstone + Calibrated Self/Panel Review | `full_ci_pass`, `reproducible_atlas_checksums`, `blind_synthetic_recovery_audit` |

## 3. Assessment Architecture (4 Complementary Layers)

1. **Diagnostic MCQs (`assessments/mcqs.yaml`, `mcq.schema.json`):** Pass threshold `0.85` (`0.75` for `M0`). Every incorrect distractor (`A`–`D`) carries a unique `misconception_id` and high-information remediation feedback explaining *why* the assumption fails.
2. **Short-Answer, Proofs & "Spot the Flaw" (`assessments/short_answer.yaml`):** Pass threshold `0.80` rubric-scored. Full solutions are reserved for the separate private companion repository (`solution_location: "private-companion-repo"`).
3. **Executable Coding Labs (`labs/starter/` + `tests/`):** `100%` pass required on `pytest` suites covering unit correctness, gradient checks (`check_grads` / complex-step), convergence-rate slopes, and deterministic fixed-seed SBC/calibration.
4. **CURE Mini-Projects & Capstones (`mini_project/` + `rubrics/`):** Holistic 0–3 weighted rubrics (`rubric.schema.json`) paired with **calibrated gold and subtly-flawed exemplars** so solo learners calibrate judgment before self-auditing (Falchikov & Goldfinch, 2000). Capstones require `>= 0.85` rubric score, independent/panel review, and an explicit `limitations_and_negative_results` section.

## 4. Certificate Tiers (Open Badges 3.0 Compatible)

| Tier ID | Title | Required Modules | Capstone Rule | Hours |
| :--- | :--- | :--- | :--- | :---: |
| `foundations_micro` | Foundations Micro-Credential | `M0`–`M4` | `none` | 80–100 |
| `applied_practitioner_sciml` | Applied Practitioner — Differentiable SciML | `M0`, `M2`, `M4`, `M6`, `M7`, `M8` | `must_pass:M12` | 146–180 |
| `applied_practitioner_diagnostics` | Applied Practitioner — Regularity & Criticality Diagnostics | `M0`, `M1`, `M3`, `M5`, `M9`, `M10`, `M11` | `must_pass:M13` | 174–212 |
| `research_fellow` | Research Fellow — Fractional & Critical Neural Dynamics | `M0`–`M11` | `at_least_one_of:M12,M13` *(endorsement `dual_capstone`: `all_of:M12,M13`)* | 278–338 *(318–388)* |
