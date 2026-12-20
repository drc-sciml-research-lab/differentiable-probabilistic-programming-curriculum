# 3. Characteristic Functions, Gil-Pelaez Inversion & Centered FFT

## 3.1 Why Characteristic Functions Never Diverge

For *any* probability measure $\mu$ on $\mathbb{R}$ — even Cauchy ($\alpha = 1$) or ultra-heavy Lévy laws ($\alpha = 0.3$) — the characteristic function (CF)
$$\varphi(t) = \mathbb{E}\bigl[e^{itX}\bigr] = \int_{\mathbb{R}} e^{itx}\,d\mu(x)$$
exists, is uniformly continuous, satisfies $\varphi(0) = 1$, and obeys $|\varphi(t)| \le 1$ everywhere because $|e^{itx}| = 1$.

## 3.2 Nolan's $S^0$ Parameterization

In Nolan's $S^0$ convention (Nolan, 2020; ADR-0003), $X \sim S(\alpha, \beta, \gamma, \delta; 0)$ with $\alpha \in (0, 2]$, $\beta \in [-1, 1]$, $\gamma > 0$, $\delta \in \mathbb{R}$ has log-CF:
$$\log \varphi_{S^0}(t) = \begin{cases} -\gamma^\alpha |t|^\alpha \bigl[1 + i\beta\,\operatorname{sign}(t)\tan(\frac{\pi\alpha}{2})((\gamma|t|)^{1-\alpha} - 1)\bigr] + i\delta t, & \alpha \ne 1, \\ -\gamma |t| \bigl[1 + i\beta\frac{2}{\pi}\operatorname{sign}(t)\ln(\gamma|t|)\bigr] + i\delta t, & \alpha = 1. \end{cases}$$
Because $\lim_{\alpha \to 1} \tan(\frac{\pi\alpha}{2})((\gamma|t|)^{1-\alpha} - 1) = \frac{2}{\pi}\ln(\gamma|t|)$, the $S^0$ family is **jointly continuous** across $\alpha = 1$. Special cases:
- **Cauchy** ($\alpha = 1, \beta = 0, \gamma = 1, \delta = 0$): $\varphi(t) = e^{-|t|}$, PDF $f(x) = \frac{1}{\pi(1 + x^2)}$.
- **Gaussian** ($\alpha = 2, \beta = 0, \gamma = 1, \delta = 0$): $\varphi(t) = e^{-t^2}$, PDF $f(x) = \frac{1}{2\sqrt{\pi}}e^{-x^2/4}$ (note variance $\sigma^2 = 2\gamma^2 = 2$).

## 3.3 Gil-Pelaez (1951) Quadrature Inversion

Because $|\varphi(t)| = e^{-(\gamma|t|)^\alpha} \in L^1(\mathbb{R})$, Fourier inversion yields a smooth bounded PDF and the Gil-Pelaez CDF formula:
$$f(x) = \frac{1}{\pi} \int_0^\infty \operatorname{Re}\!\left[e^{-itx}\varphi(t)\right] dt, \qquad F(x) = \frac{1}{2} - \frac{1}{\pi} \int_0^\infty \frac{\operatorname{Im}\!\left[e^{-itx}\varphi(t)\right]}{t}\,dt.$$

Using **composite midpoint quadrature** $t_k = (k + \tfrac{1}{2})\Delta t$ on $(0, t_{\max}]$ avoids the removable $t = 0$ singularity in $F(x)$ and converges exponentially fast for analytic decaying integrands.

## 3.4 Centered FFT Inversion

On a uniform grid $x_j = (j - N/2)\Delta x$ and $t_k = (k - N/2)\Delta t$ with Nyquist relation $\Delta t\,\Delta x = \frac{2\pi}{N}$, substituting $x_j, t_k$ into $f(x_j) \approx \frac{\Delta t}{2\pi}\sum_{k=0}^{N-1} e^{-it_k x_j}\varphi(t_k)$ factors out an alternating sign $(-1)^j(-1)^k$ so a single `jnp.fft.fft` recovers the entire PDF grid in $O(N \log N)$ time.

## 3.5 Numerical Precision & Autodiff Guardrails

1. **Enforce `float64` (`ADR-0003`):** Oscillatory inversion integrals suffer severe subtractive cancellation in `float32` (capping accuracy near $10^{-5}$ or worse in the tails). `dpp_core.measure_lp.require_float64` raises immediately if `x64` is disabled or `float32` arrays are passed.
2. **Double-where masking at $\alpha = 1$:** In JAX, `jnp.where(cond, a, b)` evaluates gradients of *both* branches; an unguarded `tan(pi * alpha / 2)` branch injects `0 * inf = NaN`. Substituting `alpha_safe = jnp.where(is_one, 1.5, alpha)` before the inactive branch keeps `jax.grad` exact and finite across $\alpha = 1$.
