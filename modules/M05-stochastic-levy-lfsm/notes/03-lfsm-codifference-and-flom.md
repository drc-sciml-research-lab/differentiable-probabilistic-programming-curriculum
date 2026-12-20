# 3. Linear Fractional Stable Motion, Codifference & FLOM

## 3.1 Separating Self-Similarity $H$ From Memory $d = H - 1/\alpha$

Symmetric **linear fractional stable motion (LFSM)** generalizes fBm to $\alpha$-stable driving noise $Z_\alpha$:
$$L_{H,\alpha}(t) = \int_{-\infty}^{\infty} \bigl[(t - u)_+^d - (-u)_+^d\bigr]\,dZ_\alpha(u), \qquad d = H - \frac{1}{\alpha}.$$
- When $\alpha = 2$, $1/\alpha = 1/2$ and $d = H - 1/2$.
- When $\alpha < 2$ and $d = 0$, $L_{1/\alpha, \alpha}(t)$ is a pure **i.i.d.-increment Lévy $\alpha$-stable motion** — yet it still has $H = 1/\alpha > 1/2$!

## 3.2 Stoev–Taqqu FFT Approximation

Evaluating the moving-average kernel on midpoint nodes $u_j = (j + 0.5)/\text{mesh}$ avoids the $0^d$ singularity when $d < 0$; normalizing the discrete kernel in $\ell^\alpha$ fixes the marginal $S^0$ scale to $1$ across the entire $(H, \alpha)$ plane.

## 3.3 Codifference & FLOM (Well-Posed for All $\alpha \in (0, 2]$)

When $\alpha < 2$, sample autocovariance is undefined ($\infty$). Two rigorously well-posed replacements are:
1. **Codifference:** $\tau_X(k; \theta) = \log|\varphi_{X_t - X_{t+k}}(\theta)| - \log|\varphi_{X_t}(\theta)| - \log|\varphi_{X_{t+k}}(-\theta)|$. Always finite, vanishes under independence, and reduces to $\theta^2 \operatorname{Cov}(X_t, X_{t+k})$ at $\alpha = 2$.
2. **FLOM (Fractional Lower-Order Moments):** $\bigl(\mathbb{E}[|X|^p]\bigr)^{1/p}$ for $0 < p < \alpha$.

## 3.4 LFSM Sample-Path Gagliardo Regularity

Combining `M1` (moment existence iff $p < \alpha$) and `M3` (Gagliardo kernel singularity iff $s < H$):
$$\mathbb{E}\!\left[\,[L_{H,\alpha}]_{W^{s,p}}^p\,\right] < \infty \iff s < H \quad\text{and}\quad p < \alpha.$$
