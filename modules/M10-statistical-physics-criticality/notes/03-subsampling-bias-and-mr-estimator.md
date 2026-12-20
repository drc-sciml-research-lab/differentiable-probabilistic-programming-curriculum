# 3. Subsampling Bias & the Wilting–Priesemann MR Estimator

When only a fraction $p_{\text{obs}} \in (0, 1)$ of neurons are recorded ($a_t \sim \mathrm{Binomial}(A_t, p_{\text{obs}})$), the lag-$k$ autocovariance satisfies:
$$r_0^{\text{obs}} = p_{\text{obs}}^2 \operatorname{Var}(A) + p_{\text{obs}}(1 - p_{\text{obs}})\mathbb{E}[A], \qquad r_k^{\text{obs}} = p_{\text{obs}}^2 \operatorname{Var}(A)\,\sigma^k \quad (k \ge 1).$$
Because $r_0^{\text{obs}}$ is inflated by uncorrelated binomial observation noise, the naive lag-1 ratio $\hat{\sigma}_{\text{naive}} = r_1^{\text{obs}} / r_0^{\text{obs}}$ collapses dramatically downward (making a critical brain with $\sigma = 0.98$ look "subcritical" at $\hat{\sigma}_{\text{naive}} \approx 0.55$ when $p_{\text{obs}} = 0.05$!).

**Wilting & Priesemann (2018) Multistep Regression (MR):** Fitting
$$\log r_k^{\text{obs}} = \log b + k \log \hat{\sigma}_{\text{MR}} \qquad \text{strictly over } k \ge 1 \text{ with } r_k^{\text{obs}} > 0$$
cancels $p_{\text{obs}}^2 \operatorname{Var}(A)$ into the intercept and recovers $\sigma$ **invariantly** across arbitrary binomial subsampling!
