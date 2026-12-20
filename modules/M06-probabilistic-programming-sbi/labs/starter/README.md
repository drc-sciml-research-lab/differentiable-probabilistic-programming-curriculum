# M6 Lab Starter

Implement the four pure-JAX probabilistic programming benchmarks in `lab_stub.py`:

1. `diagnose_hmc_heavy_tail_ergodicity` — BlackJAX `nuts` + `window_adaptation` on $\mathcal{N}(0,1)$ vs. Cauchy$(0,1)$.
2. `compare_pathwise_vs_score_elbo_grad` — pathwise vs. REINFORCE (`jax.lax.stop_gradient`) variance + NumPyro `SVI`.
3. `run_tempered_smc_1d` — incremental $(\gamma_{t+1}-\gamma_t)\log\mathcal{L}$ reweighting in log-space + RWM rejuvenation.
4. `run_hierarchical_sbc_benchmark` — conjugate Normal-Normal and amortized Equinox NPE SBC rank-uniformity tests.

Verify against the reference test suite:

```bash
DPP_GRADE_STARTER=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen pytest -v modules/M06-probabilistic-programming-sbi/tests/test_m06.py
```
