# 2. Fractional Brownian Motion & Davies–Harte Circulant Embedding

## 2.1 Covariance Structure

Fractional Brownian motion (fBm) $B_H(t)$ with Hurst exponent $H \in (0, 1)$ is the unique centered self-similar Gaussian process with stationary increments:
$$\mathbb{E}[B_H(s) B_H(t)] = \tfrac{1}{2}\bigl(|s|^{2H} + |t|^{2H} - |t - s|^{2H}\bigr), \qquad B_H(0) = 0.$$
Its increment process (fractional Gaussian noise, fGn) satisfies $\gamma(k) = \tfrac{1}{2}\bigl(|k+1|^{2H} - 2|k|^{2H} + |k-1|^{2H}\bigr)$.
- $H > 1/2$: positive long-range dependence ($\sum_{k=0}^\infty \gamma(k) = \infty$, $\gamma(k) \sim H(2H-1)k^{2H-2}$).
- $H = 1/2$: standard Brownian motion (i.i.d. increments).
- $H < 1/2$: antipersistent ($\gamma(k) < 0$ for $k \ge 1$).

## 2.2 Davies–Harte FFT Algorithm

Embedding $\gamma(0), \dots, \gamma(n-1)$ into a symmetric circulant row of length $2n$, computing eigenvalues via `jnp.fft.fft`, clipping numerical round-off at `0`, multiplying by Hermitian complex Gaussian noise, and taking the real part of the inverse FFT yields **exact** fGn in $O(n \log n)$ time! Accumulating with `jnp.cumsum` anchored at `0` produces exact fBm.
