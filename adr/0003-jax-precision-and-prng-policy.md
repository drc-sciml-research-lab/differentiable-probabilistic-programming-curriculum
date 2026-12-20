# ADR-0003: JAX Ecosystem, Precision (`float64`), PRNG & Parameterisation Policy

- **Status:** Accepted
- **Date:** 2026-12-20
- **Deciders:** Davian Chin / DRC SciML Research Lab

## Context

Combining differentiable differential-equation solvers, fractional/heavy-tailed stochastic processes, and Bayesian inference exposes subtle numerical and API pitfalls across the Python scientific stack (verified via Track A & Track B primary audits):
- Default JAX `float32` breaks adaptive ODE/NUTS energy conservation and produces catastrophic cancellation in characteristic-function inversion, Gagliardo/Besov wavelet norms, and complex-step gradient verification.
- Legacy `jax.random.PRNGKey` raw uint32 arrays are deprecated under JEP 9263.
- Classical $S^1$ $\alpha$-stable parameterisation contains a discontinuity at $\alpha = 1$ ($\tan(\pi\alpha/2)$ pole), corrupting autodiff and MCMC across $\alpha = 1$.
- Several libraries referenced in legacy tutorials or older repos are deprecated or strained (`google/jaxopt` is officially deprecated; `google-deepmind/distrax` has lagging maintenance and open tail-gradient NaN issues).
- Continuous `BacksolveAdjoint` in Neural ODEs exhibits reverse-time instability on stiff/dissipative modes (Gholami et al., 2019; Kidger, 2022).

## Decision

1. **Standardized Late-2026 Functional JAX Stack:**
   - **Core & NN/SciML:** `jax`, **`equinox`** (chosen over Flax NNX because `eqx.Module` is a native callable PyTree passing directly into Diffrax/BlackJAX/NumPyro without state-splitting glue), **`diffrax`**, **`lineax`**, and **`optimistix`** (replacing deprecated `jaxopt`).
   - **Probabilistic Inference & Validation:** **`numpyro`** (primary high-level PPL and canonical `numpyro.distributions`, replacing `distrax` and avoiding legacy `tfp.substrates.jax`), **`blackjax`** (glass-box MCMC/SMC/Pathfinder/MCLMC kernels), **`optax`**, **`arviz`**, and JAX-native **`sbijax`** (for Phase 1+ SBI labs in M6/M11, avoiding PyTorch/JAX cross-framework friction).
   - **Excluded from core:** `jaxopt` (unmaintained), `distrax` (maintenance/tail-gradient risks; `distreqx` noted as optional pure-Equinox companion), and `tfp.substrates.jax`.
2. **Precision Policy (`float64` Default for Numerical Rigour):**
   - `jax.config.update("jax_enable_x64", True)` (and `JAX_ENABLE_X64=1` in CI) is **mandatory** for characteristic-function inversion (M1), complex-step gradient checks, stiff ODE solves (M4), Gagliardo/Besov wavelet slopes & MF-DFA convergence checks (M3, M5, M9), fractional calculus graded L1/Mittag-Leffler tests (M7), and ODE-in-MCMC sampling (M11).
   - `float32` is permitted *only* for documented neural ablation benchmarks after `float64` correctness is verified.
3. **Typed PRNG Hygiene:**
   - Exclusively use `jax.random.key(seed)` (never legacy `PRNGKey`), explicit functional splitting (`split_keys` / `fold_key` in `src/dpp_core/prng.py`), and record JAX version, backend, `x64` status, and seed metadata with benchmark outputs.
4. **$\alpha$-Stable Parameterisation:**
   - All samplers, likelihoods, and gradient-bearing code enforce **Nolan's $S^0$ parameterisation** (jointly continuous across all $(\alpha, \beta, \gamma, \delta)$ including $\alpha = 1$), with `jnp.where` guards preventing `NaN` gradients along the $\alpha = 1$ branch boundary (noting explicitly that at $\alpha = 2, \gamma = 1$, variance is $2\gamma^2 = 2$, i.e., $\mathcal{N}(0, 2)$).
5. **Diffrax × MCMC Contract:**
   - Default to **`RecursiveCheckpointAdjoint()`** ($\mathcal{O}(\log N)$ memory, exact discrete gradients); reserve `DirectAdjoint()` for short horizons/Hessians/nested AD, `ForwardMode` for $\lesssim 100$ parameters, and `ImplicitAdjoint` for steady-state solves. Reserve `BacksolveAdjoint` strictly as a *pedagogical failure-mode demonstration* (M4).
   - Inside MCMC/VI loops, pass **`throw=False`** to `diffrax.diffeqsolve` with tight tolerances (`rtol/atol ≈ 1e-6–1e-8` under `x64`) so unstable proposals return `NaN` for rejection instead of crashing sampling.

## Consequences

- **Positive:** Eliminates silent precision cliffs, `alpha=1` AD singularities, deprecated dependencies, and PyTorch↔JAX conversion overhead.
- **Trade-off:** `float64` roughly doubles array memory and slows consumer GPU throughput relative to `float32`, which is acceptable and preferable for CPU-first scientific verification and graduate research mastery.
