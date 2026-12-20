# 3. Tempered SMC, NPE & SBC Validation

- **Tempered SMC:** Bridges prior ($\beta_0 = 0$) to posterior ($\beta_T = 1$) via sequential importance weights and Metropolis rejuvenation — robust to multimodality and non-log-concave potentials.
- **Equinox NPE (SBI):** Handles intractable likelihoods (like $\alpha$-stable simulators with no closed-form PDF) using amortized conditional density estimation.
- **SBC:** Checks rank uniformity across synthetic prior-predictive draws (`dpp_core.testing.sbc_rank_uniformity_pvalue`).
