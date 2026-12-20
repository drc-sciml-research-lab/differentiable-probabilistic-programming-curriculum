# M7 Lab Starter

Implement the four fractional operator benchmarks in `lab_stub.py` (using $\beta \in (0, 1]$ strictly):

1. `mittag_leffler`
2. `gl_fractional_deriv_direct`
3. `gl_fractional_deriv_fft` (with `@jax.custom_vjp` w.r.t. both `y` and `beta`)
4. `measure_caputo_l1_orders`

Verify with:

```bash
DPP_GRADE_STARTER=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v modules/M07-fractional-calculus-spectral/tests/test_m07.py
```
