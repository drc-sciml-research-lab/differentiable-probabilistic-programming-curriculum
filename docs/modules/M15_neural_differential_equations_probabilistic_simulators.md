# M15 — Neural differential equations and probabilistic simulators

## Summary

Connects neural ODEs, differentiable solvers, stochastic simulators, and probabilistic parameter inference.

## Prerequisites

M12, M14

## Learning outcomes

- Implement a neural differential equation prototype.
- Connect solver parameters to probabilistic inference.
- Discuss adjoints and solver-induced error.

## Theory topics

- neural ODEs
- adjoint sensitivity
- stochastic simulators
- latent force models
- simulation-based inference

## Practical topics

- Diffrax solve
- Equinox model
- NumPyro likelihood
- posterior predictive trajectories

## Laboratory

- [Noisy trajectory fitting with differentiable solvers](../../labs/M15_neural_differential_equations/README.md)

## Notebook

- `notebooks/15_neural_differential_equations.ipynb`

## Assessment

**Type:** advanced-notebook

**Deliverable:** Probabilistic neural dynamics prototype with uncertainty visualisation.

## Lesson spine

1. Conceptual motivation.
2. Mathematical formulation.
3. Algorithmic view.
4. Implementation.
5. Failure modes.
6. Diagnostics.
7. Extension exercise.
8. Research connection.
