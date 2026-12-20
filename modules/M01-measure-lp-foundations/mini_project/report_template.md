# M1 Report Template — Measure, $L^p$ & CF Inversion Audit

## 1. Problem Statement & Hypotheses (`problem_statement_and_hypotheses`)
State the theoretical $p < \alpha$ moment boundary and Nolan $S^0$ conventions ($\sigma^2 = 2\gamma^2$ at $\alpha = 2$).

## 2. Layer-Cake Proof & Precision Policy (`layer_cake_proof_and_precision_policy`)
Present the Tonelli/layer-cake proof and document `JAX_ENABLE_X64=1` runtime metadata.

## 3. Numerical Inversion Verification (`numerical_inversion_verification`)
Report max absolute PDF/CDF errors for Gil-Pelaez and centered FFT vs. exact Cauchy ($\alpha=1$) and Gaussian ($\alpha=2$), plus `jax.grad` finiteness at $\alpha = 1$.

## 4. Tail-Boundary Diagnostics (`tail_boundary_diagnostics`)
Compare empirical $p$-th moments ($p < \alpha$ vs. $p \ge \alpha$), CCDF log-log slopes, and Hill tail estimates.

## 5. Limitations & Negative Results (`limitations_and_negative_results`)
Document quadrature truncation limits for very small $\alpha < 0.7$, FFT wraparound aliasing, and Hill estimator bias when including the distribution core.
