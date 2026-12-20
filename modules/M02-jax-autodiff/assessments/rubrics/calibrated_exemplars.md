# M2 Calibrated Grading Exemplars

## Exemplar A — Gold Standard (1.00)
- Derives $(I - J_z^\top) v = g$ and implements matrix-free `jax.vjp` backward loop in `O(1)` memory.
- Matches `complex_step_grad` to `< 1e-10` in `float64`, verifies `count_jit_compilations` (`1` vs `3`), and verifies typed PRNG determinism.

## Exemplar B — Subtly Flawed (0.58 — Fails Mastery Gate)
- Unrolls `lax.scan` instead of `@jax.custom_vjp` (fails `O(1)` memory requirement) or forgets `eqx.field(static=True)` on integer loop bounds.
- Reuses a single PRNG key across `vmap` calls.
