# 1. Lebesgue Integration, Tonelli's Theorem & the Layer-Cake Moment Boundary

## 1.1 Why Measure Theory Matters for Heavy-Tailed SciML

Classical Riemann intuition breaks down as soon as a random variable lacks a finite second moment. Heavy-tailed neural fluctuations, Lévy flights, and $\alpha$-stable innovations with $\alpha \in (0, 2)$ have probability densities with no elementary closed form (outside $\alpha \in \{1/2, 1, 2\}$) and algebraic tails:
$$\mathbb{P}(|X| > t) \sim C_\alpha\, t^{-\alpha} \qquad (t \to \infty).$$

A probability space $(\Omega, \mathcal{F}, \mathbb{P})$ paired with Lebesgue integration equips us with three indispensable tools:
- **Monotone Convergence Theorem (MCT):** If $0 \le f_n \uparrow f$ pointwise, then $\mathbb{E}[f_n] \uparrow \mathbb{E}[f]$ (allowing finite-to-infinite limit interchange without upper domination).
- **Tonelli's Theorem:** For any non-negative measurable function $g(x, t) \ge 0$ on a product of $\sigma$-finite spaces,
  $$\int \!\left(\int g(x, t)\,d\nu(t)\right) d\mu(x) = \int \!\left(\int g(x, t)\,d\mu(x)\right) d\nu(t),$$
  regardless of whether the integral is finite or $+\infty$.
- **Dominated Convergence Theorem (DCT):** If $f_n \to f$ a.s. and $|f_n| \le G$ with $\mathbb{E}[G] < \infty$, then $\mathbb{E}[f_n] \to \mathbb{E}[f]$ — the exact criterion required to differentiate under an expectation $\nabla_\theta \mathbb{E}[f(X, \theta)]$.

## 1.2 The Layer-Cake Representation

For any random variable $X$ and any exponent $p > 0$, write $|X|^p$ as a non-negative integral:
$$|X|^p = \int_0^{|X|} p t^{p-1}\,dt = \int_0^\infty p t^{p-1} \mathbf{1}_{\{|X| > t\}}\,dt.$$
Applying **Tonelli's theorem** (valid because the integrand is strictly non-negative):
$$\mathbb{E}[|X|^p] = p \int_0^\infty t^{p-1}\,\mathbb{P}(|X| > t)\,dt.$$

## 1.3 Proof of the Exact Moment Boundary $p < \alpha$

Suppose $c_1 t^{-\alpha} \le \mathbb{P}(|X| > t) \le c_2 t^{-\alpha}$ for all $t \ge t_0 > 0$ with $0 < c_1 \le c_2 < \infty$. Split the layer-cake integral at $t_0$:
$$\mathbb{E}[|X|^p] = \underbrace{p \int_0^{t_0} t^{p-1}\mathbb{P}(|X|>t)\,dt}_{\le\, t_0^p\, <\, \infty} + p \int_{t_0}^\infty t^{p-1}\mathbb{P}(|X|>t)\,dt.$$
The tail integral is sandwiched between constant multiples of
$$\int_{t_0}^\infty t^{p - 1 - \alpha}\,dt.$$
- If **$0 < p < \alpha$**, then $p - 1 - \alpha < -1$, so $\int_{t_0}^\infty t^{p-1-\alpha}\,dt = \frac{t_0^{p-\alpha}}{\alpha - p} < \infty$. Thus $\mathbb{E}[|X|^p] < \infty$.
- If **$p = \alpha$**, then $\int_{t_0}^\infty t^{-1}\,dt = \ln(\infty) = +\infty$ (the harmonic boundary!).
- If **$p > \alpha$**, then $p - 1 - \alpha > -1$, so the antiderivative diverges polynomially as $t^{p-\alpha} \to +\infty$.

**Takeaway:** For any non-Gaussian $\alpha$-stable law ($0 < \alpha < 2$), $\mathbb{E}[|X|^p] < \infty \iff p < \alpha$. In particular, variance ($p = 2$) is strictly **infinite** for all $\alpha < 2$, and the mean ($p = 1$) fails to exist for $\alpha \le 1$. Notice that in finite samples of size $N$, an empirical mean $\frac{1}{N}\sum_{i=1}^N |X_i|^p$ still returns a finite floating-point number — it simply drifts upward via rare extreme jumps scaling like $M_N \asymp N^{1/\alpha}$.
