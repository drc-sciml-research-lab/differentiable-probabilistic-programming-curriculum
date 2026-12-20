# 2. Orthogonal Wavelets & Besov Space Equivalence

## 2.1 Periodized Filter Banks via `lax.conv_general_dilated`

For an orthogonal QMF filter pair $(h_0, h_1)$ of even length $L$ (Haar: $L = 2$; Daubechies-3: $L = 6$, 3 vanishing moments), circularly wrapping $L - 2$ trailing samples onto the left edge before stride-2 `VALID` convolution produces an exact orthogonal transformation $\mathbb{R}^{N} \to \mathbb{R}^{N/2} \oplus \mathbb{R}^{N/2}$. Iterating $J$ levels conserves $\ell^2$ energy identically (**Parseval's theorem**):
$$\|x\|_2^2 = \|c_J\|_2^2 + \sum_{\ell=1}^J \|d_\ell\|_2^2.$$

## 2.2 Besov Sequence-Space Equivalence

For a sufficiently smooth wavelet basis with $r > s$ vanishing moments, a function $f \in L^p([0,1])$ lies in the Besov space $B^s_{p,q}([0,1])$ ($0 < p, q \le \infty$, $s > \max(0, 1/p - 1)$) if and only if its orthonormal wavelet coefficients satisfy:
$$\|f\|_{B^s_{p,q}} \asymp \|c_{m_0}\|_{\ell^p} + \left(\sum_{m=m_0}^{\infty} \left[2^{m\bigl(s + \frac{1}{2} - \frac{1}{p}\bigr)} \|d_m\|_{\ell^p}\right]^q\right)^{1/q} < \infty$$
(with $\sup_m$ when $q = \infty$). Here $m$ indexes the dyadic resolution ($2^m$ coefficients spanning $[0,1]$).

## 2.3 The Critical Regularity Slope $s^*(p)$

Writing the per-scale average $\ell^p$ magnitude $\overline{\mu}_m(p) = \bigl(2^{-m}\sum_{k=1}^{2^m} |d_{m,k}|^p\bigr)^{1/p} = 2^{-m/p}\|d_m\|_{\ell^p}$, the Besov weight cancels $2^{-m/p}$ cleanly:
$$2^{m(s + 1/2 - 1/p)}\|d_m\|_{\ell^p} = 2^{m(s + 1/2)}\overline{\mu}_m(p).$$
Therefore $\log_2 \overline{\mu}_m(p) \sim -m\bigl(s^*(p) + \tfrac{1}{2}\bigr) + \text{const}$, giving a single linear-regression estimator for **both** dense rough signals and sparse discontinuous signals!
