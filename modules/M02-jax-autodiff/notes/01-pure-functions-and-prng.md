# 1. Pure Functions, XLA Caching & Explicit PRNG

JAX transforms (`jit`, `vmap`, `grad`) trace Python functions into an intermediate representation (`jaxpr`) assuming **referential transparency** — no hidden mutable globals, no in-place mutation, and no side effects.

- **Recompilation trap:** `jax.jit` keys its compilation cache on abstract `(shape, dtype, static_arg)` signatures. Calling `jitted(x)` with 10 identical shapes compiles **once**; calling it with 10 varying sequence lengths triggers **10 full XLA compilations**!
- **Explicit typed PRNG (`ADR-0003`):** Use `jax.random.key(seed)` and `split`/`fold_in`. Never reuse a key across independent draws or mutate global RNG state inside `jit`/`vmap`.
