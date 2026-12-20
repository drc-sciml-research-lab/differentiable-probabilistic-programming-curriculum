# 02 — Grünwald-Letnikov Toeplitz-FFT & Custom Reverse-Correlation VJP

The Grünwald-Letnikov weights satisfy $w_0 = 1$, $w_k = w_{k-1}\left(1 - \frac{\beta+1}{k}\right)$, decaying algebraically as $|w_k| = O(k^{-\beta-1})$.
Direct application costs $O(N^2)$, whereas zero-padded causal FFT convolution cuts runtime and memory to $O(N \log N)$.
The transpose of a lower-triangular Toeplitz operator is a reverse causal convolution: $\bar{y} = \Delta t^{-\beta}\,\mathrm{rev}(w * \mathrm{rev}(g))$.
Differentiating the recurrence gives $\frac{\partial w_k}{\partial \beta} = \frac{\partial w_{k-1}}{\partial \beta}\left(1 - \frac{\beta+1}{k}\right) - \frac{w_{k-1}}{k}$, enabling exact $O(N\log N)$ gradients w.r.t. $\beta$ inside `@jax.custom_vjp`.
