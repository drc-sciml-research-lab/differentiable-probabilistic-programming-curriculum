# M13 — Probabilistic time-series models

## Summary

Introduces autoregressive, latent state-space, random-walk, and stochastic volatility models for uncertainty-aware forecasting.

## Prerequisites

M04, M07

## Learning outcomes

- Specify simple time-series generative models.
- Use scan-friendly latent dynamics.
- Generate forecast distributions.

## Theory topics

- state-space models
- autoregression
- latent dynamics
- forecasting
- smoothing

## Practical topics

- lax.scan dynamics
- AR(1)
- Gaussian random walk
- stochastic volatility

## Laboratory

- [Bayesian forecasting with latent states](../../labs/M13_time_series/README.md)

## Notebook

- `notebooks/13_time_series_models.ipynb`

## Assessment

**Type:** forecast-report

**Deliverable:** Forecasting notebook with uncertainty bands and posterior predictive critique.

## Lesson spine

1. Conceptual motivation.
2. Mathematical formulation.
3. Algorithmic view.
4. Implementation.
5. Failure modes.
6. Diagnostics.
7. Extension exercise.
8. Research connection.
