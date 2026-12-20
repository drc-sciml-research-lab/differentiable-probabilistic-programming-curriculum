# 3. Gagliardo Seminorms, Weierstrass Functions & Sparse Jumps

## 3.1 Sobolev–Slobodeckij (Gagliardo) Seminorms

For $s \in (0, 1)$ and $p \in (0, \infty)$, the fractional Sobolev–Slobodeckij space $W^{s,p}([0,1]) = B^s_{p,p}([0,1])$ (for $s \notin \mathbb{N}$ and $p \ge 1$) is equipped with the Gagliardo seminorm:
$$[f]_{W^{s,p}} = \left(\int_0^1 \int_0^1 \frac{|f(u) - f(v)|^p}{|u - v|^{1 + sp}}\,du\,dv\right)^{1/p}.$$
For $f$ with increments $|f(u) - f(v)| \asymp |u - v|^H$, the double integral behaves like $\int_0^1 r^{(H - s)p - 1}\,dr$, which converges **iff $s < H$** — the exact sample-path regularity law revisited for LFSM in `M5`!

## 3.2 Dense Roughness (Weierstrass) vs. Sparse Discontinuities (Jumps)

1. **Weierstrass function** $W_\gamma(t) = \sum_{k=0}^{K} 2^{-k\gamma}\cos(2\pi 2^k t)$ ($\gamma \in (0, 1)$): Rough *everywhere*. All $2^m$ detail coefficients at resolution $m$ scale as $2^{-m(\gamma + 1/2)}$, so:
   $$s^*(p) = \gamma \qquad \text{independently of } p.$$
2. **Piecewise-smooth jump** $f(t) = \mathbf{1}_{[1/4, 3/4)}(t)$: Smooth everywhere except at two isolated points. Only $O(1)$ wavelets straddle each jump, each with $|d_{m,k}| \asymp 2^{-m/2}$, so $\|d_m\|_{\ell^p} \asymp 2^{-m/2}$ and:
   $$s^*(p) = \frac{1}{p}.$$
   - In Hilbert space $L^2$ ($p = 2$): $s^*(2) = 0.5$ (barely below $H^{1/2}$).
   - In $L^1$ ($p = 1$, BV-like): $s^*(1) = 1.0$.
   - In quasi-Banach $p = 0.5$: $s^*(0.5) = 2.0$! Sparse compression explains why non-linear wavelet shrinkage and Besov $p < 1$ priors beat $L^2$ Tikhonov smoothing on jumps.
