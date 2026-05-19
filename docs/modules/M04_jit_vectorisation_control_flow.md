# M04 — JIT compilation, vectorisation, and control flow

## Summary

Teaches JIT boundaries, batching with vmap, recurrence with scan, and accelerator-aware code structure.

## Prerequisites

M02, M03

## Learning outcomes

- Use jit to compile pure numerical functions.
- Use vmap for batched computation.
- Use lax.scan for recurrent simulations.

## Theory topics

- tracing
- static arguments
- batching
- control-flow primitives
- compilation overheads

## Practical topics

- jit
- vmap
- lax.scan
- debug.print
- benchmarking

## Laboratory

- [Vectorised stochastic simulations](../../labs/M04_vectorised_simulations/README.md)

## Notebook

- `notebooks/04_jit_vmap_scan.ipynb`

## Assessment

**Type:** notebook

**Deliverable:** Performance refactor comparing Python loop, vectorised JAX, jit, vmap, and scan.

## Lesson spine

1. Conceptual motivation.
2. Mathematical formulation.
3. Algorithmic view.
4. Implementation.
5. Failure modes.
6. Diagnostics.
7. Extension exercise.
8. Research connection.
