# Setup

## Recommended environment

Use `mamba` or `conda` for the base environment and `pip` for packages that move quickly in the JAX ecosystem.

```bash
mamba env create -f environment.yml
mamba activate diffprobprog
python -m ipykernel install --user --name diffprobprog --display-name "Python (diffprobprog)"
```

## Validation

```bash
make validate
make test
```

## Hardware notes

The curriculum should run on CPU by default. GPU/TPU support is useful for extension projects but should not be required for the core modules.
