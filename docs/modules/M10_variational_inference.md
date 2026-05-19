# M10 — Variational inference and SVI

## Summary

Covers approximate posteriors, KL divergence, the ELBO, auto-guides, stochastic optimisation, and approximation pathologies.

## Prerequisites

M06, M07

## Learning outcomes

- Derive the ELBO conceptually.
- Fit models using SVI and auto-guides.
- Compare VI with MCMC.

## Theory topics

- KL divergence
- ELBO
- mean-field approximations
- reparameterisation trick
- amortised inference

## Practical topics

- SVI
- Trace_ELBO
- AutoNormal
- AutoMultivariateNormal
- Optax integration

## Laboratory

- [SVI versus NUTS on regression models](../../labs/M10_variational_inference/README.md)

## Notebook

- `notebooks/10_variational_inference.ipynb`

## Assessment

**Type:** comparison-report

**Deliverable:** MCMC versus SVI comparison discussing speed, uncertainty, and approximation error.

## Lesson spine

1. Conceptual motivation.
2. Mathematical formulation.
3. Algorithmic view.
4. Implementation.
5. Failure modes.
6. Diagnostics.
7. Extension exercise.
8. Research connection.
