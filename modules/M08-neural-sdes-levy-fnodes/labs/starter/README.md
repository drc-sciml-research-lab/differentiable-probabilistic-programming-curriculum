# M8 Lab Starter

Implement the stochastic dynamics & heavy-tail loss primitives in `lab_stub.py`:

1. `euler_maruyama_order_study`
2. `jump_girsanov_guard`
3. `ecf_flom_loss`
4. `run_anomalous_diffusion_ablation`

Verify with:

```bash
DPP_GRADE_STARTER=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v modules/M08-neural-sdes-levy-fnodes/tests/test_m08.py
```
