# Contributing

## Contribution principles

Contributions should preserve the curriculum's core design:

- Theory and implementation should be tightly coupled.
- Every practical activity should have a modelling purpose.
- Bayesian examples should include model criticism, not only posterior sampling.
- JAX examples should respect functional, transformation-friendly coding style.
- Advanced examples should include failure modes and diagnostics.

## Adding a module

1. Add a module record to `curriculum/index.yml`.
2. Add a written guide page under `docs/modules/`.
3. Add a lab folder under `labs/`.
4. Add a notebook under `notebooks/`.
5. Run `make validate` and `make test`.

## Notebook rules

- Keep notebooks reproducible from a fresh kernel.
- Use deterministic PRNG seeds in examples.
- Keep long-running cells optional or guarded.
- Prefer small synthetic data unless the module explicitly requires external data.
- Include interpretation cells, not just code.

## Pull request checklist

- [ ] Curriculum metadata validates.
- [ ] Referenced files exist.
- [ ] New notebooks run from a clean kernel.
- [ ] Model diagnostics are included where applicable.
- [ ] No large generated artefacts are committed.
