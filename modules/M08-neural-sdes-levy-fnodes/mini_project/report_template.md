# M8 Report Template — Neural SDEs, Lévy-SDEs & Caputo fNODEs

**Author:** *(Insert name)*  
**Commit / Seed / Hardware:** *(Insert git SHA, explicit `jax.random.key` seed, CPU/GPU & XLA version)*

## 1. `problem_statement_and_regime`
Separate memory order $\beta \in (0, 1]$ from Lévy tail index $\alpha \in (0, 2]$ and specify the target anomalous-diffusion law.

## 2. `euler_maruyama_strong_weak`
Report coupled antithetic GBM log-log slopes for strong ($L^2$, theory $0.5$) and weak (mean, theory $1.0$) errors.

## 3. `girsanov_guard_and_ecf_flom`
Document `jump_girsanov_guard` enforcement, measure-theoretic failure of Wiener-measure KL, and finite `jax.grad` audit of `ecf_flom_loss` at $\alpha = 1.3$.

## 4. `anomalous_diffusion_ablation`
Compare terminal ECF/FLOM losses and sample histograms for `NeuralSDE`, `LevyNeuralSDE`, and deterministic `CaputoFNODE`.

## 5. `limitations_and_negative_results`
Explain why deterministic fNODEs miss jump dispersion, why terminal marginals alone cannot identify temporal memory, and compute costs of nested `VirtualBrownianTree` differentiation.
