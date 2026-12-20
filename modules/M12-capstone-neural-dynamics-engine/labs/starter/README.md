# M12 Lab Starter

Implement the three capstone verification entry points in `lab_stub.py`:

1. `run_gradient_and_stability_suite`
2. `generate_reproducible_paper_figures` (returning full 64-char `figures_sha256`)
3. `verify_sciml_and_fellow_certificates`

Verify with:

```bash
DPP_GRADE_STARTER=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v modules/M12-capstone-neural-dynamics-engine/tests/test_m12.py
```
