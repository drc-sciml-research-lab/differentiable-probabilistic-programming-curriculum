# 1. Branching Criticality & Neuronal Avalanches

A driven Poisson branching process evolves as:
$$A_{t+1} \sim \mathrm{Poisson}(\sigma A_t + h_t),$$
with branching parameter $\sigma \ge 0$ and external drive $h_t > 0$.
- **Subcritical ($\sigma < 1$):** Stationary mean $\mathbb{E}[A] = \frac{\mathbb{E}[h]}{1 - \sigma}$ and exponential autocorrelation decay $r_k = r_0 \sigma^k$.
- **Critical ($\sigma \to 1^-$):** Diverging susceptibility $\frac{1}{1-\sigma}$ and correlation time $\tau_{\text{corr}} = -1/\ln\sigma$, generating power-law avalanche sizes $P(S) \propto S^{-3/2}$ in the mean-field directed-percolation class.
- **Supercritical ($\sigma > 1$):** Runaway explosion unless inhibited by refractory/adaptation dynamics ($\beta < 1$).
