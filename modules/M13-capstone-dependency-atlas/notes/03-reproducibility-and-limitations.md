# 3. Reproducibility, Certification & Negative Results (`limitations_and_negative_results`)

A capstone monograph earns `applied_practitioner_diagnostics` certification only when:
- Canonical `atlas_sha256` reproduces identically across repeated runs (`float64`, typed PRNG keys).
- All 6 invariants of `curriculum/dag.yaml` and every module test suite pass CI.
- Negative results and breakdown regimes (small-sample variance for $\alpha < 1.2$, lognormal vs. power-law ambiguity, prior-boundary misspecification in amortized NPE, and finite-truncation bias in FFT-LFSM) are disclosed explicitly.
