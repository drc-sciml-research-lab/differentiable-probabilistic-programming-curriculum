# M6 Report Template — Probabilistic Programming & SBC Audit

**Author:** *(Insert name)*  
**Commit / Seed / Hardware:** *(Insert git SHA, explicit `jax.random.key` seed, CPU/GPU & XLA version)*

## 1. `problem_statement_and_tail_regime`
State the light-tailed ($\mathcal{N}(0,1)$) vs. heavy-tailed (Cauchy$(0,1)$, $\alpha=1$) target densities, potentials $U(x)$, and moment finiteness conditions ($p < \alpha$).

## 2. `nuts_ergodicity_and_elbo_audit`
Report BlackJAX `nuts` step size, `acf1`, max $|x|$, and mean leapfrog steps alongside Livingstone et al. (2019). Include pathwise vs. REINFORCE variance reduction factor (VRF) and NumPyro `SVI(Trace_ELBO)` fit parameters.

## 3. `tempered_smc_and_npe_comparison`
Document the temperature schedule, incremental log-weight formula, RWM rejuvenation acceptance behavior, and posterior mean/SD compared to the exact conjugate posterior. Explain why amortized Equinox NPE replaces likelihood-based MCMC when $p(y\mid\theta)$ is intractable.

## 4. `sbc_calibration_and_coverage`
Embed the rank histograms, KS uniformity $p$-values, and empirical 90% CI coverage for both conjugate and Equinox NPE posteriors. Explicitly address posterior contraction so prior-return degeneracy is ruled out.

## 5. `limitations_and_negative_results`
Document failure modes (mode-seeking reverse KL in mean-field SVI, heavy-tail excursions in Euclidean HMC, misspecification blind spots in prior-predictive SBC) and compute/runtime trade-offs.
