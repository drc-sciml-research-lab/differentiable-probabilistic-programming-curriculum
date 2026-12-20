# 2. Clauset–Shalizi–Newman (CSN) Power-Law Falsification

Fitting an ordinary least-squares line to a log-log histogram produces wildly biased exponents and accepts exponential or lognormal distributions as "power laws" (Clauset, Shalizi & Newman, 2009). The rigorous CSN workflow requires:
1. **MLE above $x_{\min}$:** $\hat{\tau} = 1 + n\bigl[\sum_{i=1}^n \ln(x_i / x_{\min})\bigr]^{-1}$, choosing $x_{\min}$ to minimize the KS distance between empirical and theoretical CDFs.
2. **Vuong log-likelihood ratio tests:** Compare the power law directly against alternative heavy- or medium-tailed hypotheses (exponential, truncated lognormal) using standardized ratio $R = \frac{\text{LLR}}{\sqrt{n}\,s_{\text{diff}}}$ and two-sided $p$-value $\operatorname{erfc}(|R|/\sqrt{2})$.
3. **Mimicry warning:** Even genuine power laws with $\tau \approx 1.5$ can arise from i.i.d. $\alpha$-stable bursts ($\alpha \approx 0.5$–$1.5$) with zero branching dynamics!
