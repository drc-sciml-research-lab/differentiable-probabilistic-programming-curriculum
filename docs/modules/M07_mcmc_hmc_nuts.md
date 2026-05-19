# M07 — MCMC, HMC, and NUTS

## Summary

Explains Monte Carlo estimation, Markov chains, Hamiltonian dynamics, leapfrog integration, NUTS, warm-up, and diagnostics.

## Prerequisites

M03, M06

## Learning outcomes

- Explain why HMC uses gradients.
- Run NUTS in NumPyro.
- Interpret divergences, ESS, and R-hat.

## Theory topics

- Monte Carlo integration
- Markov chains
- Hamiltonian Monte Carlo
- No-U-Turn Sampler
- diagnostics

## Practical topics

- MCMC
- NUTS
- warmup
- num_chains
- diagnostics
- posterior extraction

## Laboratory

- [Posterior sampling and diagnostics](../../labs/M07_mcmc_hmc_nuts/README.md)

## Notebook

- `notebooks/07_mcmc_hmc_nuts.ipynb`

## Assessment

**Type:** diagnostic-report

**Deliverable:** MCMC diagnostic report including trace, rank, ESS, R-hat, and divergence analysis.

## Lesson spine

1. Conceptual motivation.
2. Mathematical formulation.
3. Algorithmic view.
4. Implementation.
5. Failure modes.
6. Diagnostics.
7. Extension exercise.
8. Research connection.
