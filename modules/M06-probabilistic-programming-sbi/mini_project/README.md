# M6 Mini-Project — Probabilistic Programming & Heavy-Tail Calibration Audit

Benchmark four differentiable/probabilistic inference algorithms across light- and heavy-tailed hierarchical targets:

1. **BlackJAX NUTS** (`window_adaptation`) on $\mathcal{N}(0,1)$ vs. Cauchy$(0,1)$ — quantify lag-1 ACF, max tail excursion, and mean leapfrog steps.
2. **Pathwise vs. REINFORCE ELBO gradients & NumPyro `SVI`** — compare empirical variance against the exact analytic derivative $\partial_\mu \mathrm{ELBO}$ and verify `stop_gradient` hygiene.
3. **Pure-JAX Tempered SMC** — incremental log-space reweighting $(\gamma_{t+1}-\gamma_t)\log\mathcal{L}$ with `logsumexp` normalization and RWM rejuvenation.
4. **Simulation-Based Calibration (SBC)** — compare conjugate Normal-Normal and amortized Equinox NPE rank histograms, KS $p$-values, and 90% CI coverage, noting the prior-return caveat.

Submit using `report_template.md` (all five required sections matching `assessments/rubrics/default_rubric.yaml`).
