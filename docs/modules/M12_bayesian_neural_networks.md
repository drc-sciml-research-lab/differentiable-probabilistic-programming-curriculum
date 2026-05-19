# M12 — Bayesian neural networks

## Summary

Combines neural network function approximation with prior distributions over weights and variational posterior inference.

## Prerequisites

M04, M10

## Learning outcomes

- Implement deterministic and Bayesian MLPs.
- Separate aleatoric and epistemic uncertainty conceptually.
- Calibrate posterior predictive intervals.

## Theory topics

- Bayesian neural networks
- function-space priors
- epistemic uncertainty
- aleatoric uncertainty
- calibration

## Practical topics

- MLP in JAX
- NumPyro priors over weights
- SVI
- posterior predictive bands

## Laboratory

- [Bayesian MLP for nonlinear regression](../../labs/M12_bayesian_neural_networks/README.md)

## Notebook

- `notebooks/12_bayesian_neural_networks.ipynb`

## Assessment

**Type:** portfolio-notebook

**Deliverable:** Deterministic versus Bayesian neural regression comparison.

## Lesson spine

1. Conceptual motivation.
2. Mathematical formulation.
3. Algorithmic view.
4. Implementation.
5. Failure modes.
6. Diagnostics.
7. Extension exercise.
8. Research connection.
