# Differentiable and Probabilistic Programming

**Theory, Algorithms, and Scientific Implementation with JAX and NumPyro**

This repository is a curriculum spine for a research-facing learning guide on differentiable and probabilistic programming. It balances mathematical foundations, algorithmic understanding, practical implementation, Bayesian workflow, and scientific machine learning applications.

The primary implementation stack is **JAX** and **NumPyro**, with optional extensions using Optax, ArviZ, Equinox, Diffrax, BlackJAX, PyMC, Pyro, TensorFlow Probability, and Stan.

## Repository purpose

This repo is designed to support three things:

1. A structured written guide.
2. Executable notebook laboratories.
3. Reproducible curriculum metadata that can be validated and transformed into syllabuses, websites, checklists, or assessment plans.

## High-level curriculum map

| Part | Theme | Modules |
|---|---|---|
| P01 | Orientation and conceptual foundations | M01 |
| P02 | JAX as a differentiable programming substrate | M02--M04 |
| P03 | Generative modelling and NumPyro fundamentals | M05--M06 |
| P04 | Inference algorithms and Bayesian workflow | M07--M11 |
| P05 | Differentiable probabilistic ML and scientific models | M12--M15 |
| P06 | Capstone and research practice | M16 |

## Quick start

```bash
# Create environment with conda/mamba
mamba env create -f environment.yml
mamba activate diffprobprog

# Validate the curriculum metadata
make validate

# Run tests
make test

# Build docs locally, if using MkDocs
make docs
```

## Core directories

```text
docs/          Written learning guide pages.
curriculum/    Machine-readable curriculum metadata.
schema/        JSON Schema definitions for curriculum validation.
notebooks/     Jupyter notebooks for practical laboratories.
labs/          Lab briefs and exercise specifications.
projects/      Capstone and extension project templates.
assessment/    Rubrics, grading schemas, and checklists.
src/           Small helper package for data loading, plotting, and validation.
tools/         Utility scripts.
tests/         Automated checks for schema validity and broken paths.
```

## Pedagogical pattern

Each module should include:

1. Conceptual motivation.
2. Mathematical formulation.
3. Algorithmic view.
4. JAX or NumPyro implementation.
5. Failure modes.
6. Diagnostics.
7. Extension exercise.
8. Research connection.

## Curriculum metadata

The main curriculum metadata file is:

```text
curriculum/index.yml
```

It is validated against:

```text
schema/curriculum.schema.json
```

The metadata is intentionally explicit: each module records its prerequisites, learning outcomes, theory topics, practical topics, frameworks, labs, notebooks, and assessment deliverables.

## Suggested authoring workflow

1. Add or edit module metadata in `curriculum/index.yml`.
2. Add the corresponding written lesson in `docs/modules/`.
3. Add a lab brief in `labs/`.
4. Add a notebook in `notebooks/`.
5. Run `make validate`.
6. Add tests or path checks if the module introduces new assets.

## Licence

This scaffold uses the MIT Licence by default. Replace it if the curriculum content should use a different licence, such as CC BY 4.0 for educational materials.
