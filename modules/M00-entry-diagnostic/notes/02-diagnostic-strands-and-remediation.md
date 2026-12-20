# 02 — Diagnostic Strands & Compact Mathematical Refresher

## Strand 1 — Analysis & Improper Integrals (`M0-LO1` → `M1`)

- **$p$-integral convergence boundaries:**
  - At infinity: $\int_1^\infty x^{-p}\,dx < \infty \iff p > 1$.
  - At zero: $\int_0^1 x^{-p}\,dx < \infty \iff p < 1$.
  - Therefore $\int_0^\infty x^{-p}\,dx$ **never converges** for any single $p \in \mathbb{R}$ — you must split near $0$ and $\infty$.
- **Asymptotic log-vs-power hierarchy:** For every $\varepsilon > 0$, $\ln x = o(x^\varepsilon)$ as $x \to \infty$ (and $|\ln x| = o(x^{-\varepsilon})$ as $x \to 0^+$). That is why $\mathbb{E}[|\ln|X||] < \infty$ holds for heavy-tailed laws even when $\mathbb{E}[|X|] = \infty$.
- **Mean value vs. dominated convergence:** Exchanging $\frac{d}{d\theta}\int f(x,\theta)\,dx = \int \partial_\theta f(x,\theta)\,dx$ requires an integrable dominating envelope $|\partial_\theta f| \le g \in L^1$ — crucial for pathwise vs. score-function gradient estimators (`M6`).

## Strand 2 — Linear Algebra & Conditioning (`M0-LO2` → `M2`)

- **Symmetric spectral theorem (`np.linalg.eigh`):** Any real symmetric $A = A^T$ admits $A = Q \Lambda Q^T$ with real eigenvalues $\lambda_1 \le \dots \le \lambda_n$ and orthonormal eigenvectors ($Q^T Q = I$). Always prefer `eigh` over `eig` for covariance, Hessian, and kernel matrices: it guarantees real eigenvalues and exact orthogonality.
- **Definiteness & condition number:** For symmetric $A$, SPD $\iff \lambda_{\min} > 0$, and $\kappa_2(A) = \max_i |\lambda_i| / \min_i |\lambda_i|$.
- **Normal-equations trap:** Solving $\min_x \|Ax - b\|_2$ via $(A^T A)x = A^T b$ squares the condition number: $\kappa_2(A^T A) = \kappa_2(A)^2$. In `float64` ($\epsilon_{\text{mach}} \approx 2.2 \times 10^{-16}$), once $\kappa_2(A) \gtrsim 10^8$, forming $A^T A$ destroys all 16 digits of accuracy — use QR or SVD (`np.linalg.lstsq`).
- **Linear ODE stability:** $y' = Ay$ decays as $t \to \infty$ iff every eigenvalue has strictly negative real part ($\operatorname{Re}(\lambda_i) < 0$), motivating stiff A-/L-stable solvers (`M4`).

## Strand 3 — Probability & Tail Intuition (`M0-LO3` → `M1`)

- **Heavy tails break the LLN:** For standard Cauchy $X \sim \text{Cauchy}(0, 1)$, $\mathbb{E}[|X|] = \infty$ (the integral $\int_{-\infty}^\infty \frac{|x|}{\pi(1+x^2)}\,dx$ diverges logarithmically). By characteristic functions ($\phi_X(t) = e^{-|t|}$), the sample mean $\bar{X}_N = \frac{1}{N}\sum_{i=1}^N X_i$ satisfies $\bar{X}_N \stackrel{d}{=} X_1$ for **every** $N \ge 1$ — averaging never shrinks the spread!
- **Change-of-variables Jacobian:** If $Y = g(X)$ with smooth monotone $g$, then $p_Y(y) = p_X(g^{-1}(y)) \left|\frac{d}{dy} g^{-1}(y)\right|$ (in $\mathbb{R}^d$, $|\det J_{g^{-1}}(y)|$). Forgetting the absolute-value Jacobian breaks normalizing flows, MCMC constrained transforms, and HMC reparameterizations (`M6`).
- **Zero correlation $\neq$ independence:** For $X \sim \mathcal{N}(0, 1)$ and $Y = X^2$, $\operatorname{Cov}(X, Y) = \mathbb{E}[X^3] = 0$, yet $Y$ is a deterministic function of $X$.

## Strand 4 — Python, NumPy & Functional Hygiene (`M0-LO4` → `M2`)

- **Right-aligned broadcasting:** NumPy aligns trailing dimensions; size-1 axes stretch, missing leading axes prepend `1`. Adding `(N, 1)` to `(N,)` silently creates an **`(N, N)` matrix** instead of raising an error!
- **Overflow-safe `logsumexp`:** Computing `exp(z) / sum(exp(z))` overflows to `nan` when $z \ge 710$ in `float64` (or $z \ge 89$ in `float32`). Always shift by $m = \max(z)$: $\operatorname{softmax}(z) = \exp(z - m) / \sum \exp(z - m)$.
- **Pure functions & explicit RNG:** Mutating global arrays or relying on global `np.random.seed(...)` breaks reproducibility and breaks JAX transformations (`jit`, `vmap`, `grad`). Prefer pure functions returning new arrays and explicit generators (`np.random.default_rng(seed)` in `M0`; `jax.random.key(seed)` from `M1` onward).
