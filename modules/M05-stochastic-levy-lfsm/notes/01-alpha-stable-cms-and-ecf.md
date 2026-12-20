# 1. $\alpha$-Stable Laws, Nolan $S^0$ CMS Sampling & ECF Validation

## 1.1 Generalized Central Limit Theorem

A random variable $X$ is **stable** if sums of independent copies reproduce its law up to scale and shift. Under the GCLT, normalized sums $a_N^{-1}\sum_{i=1}^N X_i - b_N$ converge to an $\alpha$-stable law $S(\alpha, \beta, \gamma, \delta; 0)$ with $\alpha \in (0, 2]$, where $a_N \asymp N^{1/\alpha}$.

## 1.2 Chambers–Mallows–Stuck (1976) in Nolan $S^0$

For $U \sim \mathrm{Unif}(-\pi/2, \pi/2)$ and $W \sim \mathrm{Exp}(1)$ independent, Nolan's $S^0$ transform subtracts $\zeta = \beta\tan(\pi\alpha/2)$ for $\alpha \ne 1$, eliminating the catastrophic $S^1$ pole at $\alpha = 1$. Inside JAX we pair $S^0$ with **double-where masking** (`a_safe = jnp.where(is_one, 1.5, alpha)`) so `jax.grad` stays finite across $\alpha = 1$ even when $\beta \ne 0$.

## 1.3 Empirical Characteristic Function (ECF) Goodness-of-Fit

Because PDFs lack closed forms for general $(\alpha, \beta)$ and second moments diverge, distribution validation tests $\widehat{\varphi}_N(t) = \frac{1}{N}\sum_{j=1}^N e^{itX_j}$ directly against $\varphi_{S^0}(t)$ on a bounded frequency grid $t \in [0.1, 2.0]$.
