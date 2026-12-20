# 0. Track 2 Quickstart Primer — $\alpha$-Stable Laws & Heavy Tails (`M5` Bridge)

For `sciml_modeling` learners skipping `M5`, keep three essentials in mind:
1. **Stability index $\alpha \in (0, 2]$:** Governs tail decay $\mathbb{P}(|X| > t) \sim C t^{-\alpha}$. Variance is finite **only** at $\alpha = 2$ (Gaussian).
2. **Nolan $S^0$ parameterization:** Smooth across $\alpha = 1$, enabling finite JAX gradients (`dpp_core.processes.sample_alpha_stable`).
3. **Why heavy tails break inference:** Both HMC geometric ergodicity and quadratic ELBO / likelihood objectives assume light tails ($\beta \ge 1$ in $\exp(-|x|^\beta)$); Cauchy ($\nu = 1$) and $\alpha < 2$ laws violate those guarantees!
