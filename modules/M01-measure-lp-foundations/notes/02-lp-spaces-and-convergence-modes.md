# 2. $L^p$ Spaces & Modes of Convergence

## 2.1 Normed vs. Quasi-Normed Regime

For a measure space $(\Omega, \mathcal{F}, \mathbb{P})$ and $0 < p < \infty$, define:
$$\|X\|_{L^p} = \left(\mathbb{E}[|X|^p]\right)^{1/p}.$$

- **$p \ge 1$ (Banach space):** Minkowski's triangle inequality $\|X + Y\|_{L^p} \le \|X\|_{L^p} + \|Y\|_{L^p}$ holds, unit balls are convex, and dual spaces satisfy $(L^p)^* \cong L^q$ with $\frac{1}{p} + \frac{1}{q} = 1$ ($1 \le p < \infty$).
- **$0 < p < 1$ (quasi-Banach / Fréchet regime):** Triangle inequality weakens to the quasi-triangle inequality:
  $$\|X + Y\|_{L^p} \le 2^{1/p - 1}\bigl(\|X\|_{L^p} + \|Y\|_{L^p}\bigr).$$
  The unit ball is **non-convex**, yet $\|X\|_{L^p}^p = \mathbb{E}[|X|^p]$ satisfies subadditivity $(a + b)^p \le a^p + b^p$ and induces a complete translation-invariant metric $d_p(X, Y) = \mathbb{E}[|X - Y|^p]$. Because $\alpha$-stable laws only possess finite moments for $p < \alpha$, when $\alpha \le 1$ we *must* work in quasi-Banach spaces (and Besov spaces $B^s_{p,q}$ with $p < 1$ in `M3`).

## 2.2 Nesting on Probability Spaces

Because $\mathbb{P}(\Omega) = 1 < \infty$, Jensen's / Hölder's inequality gives:
$$0 < p_1 < p_2 \implies \|X\|_{L^{p_1}} \le \|X\|_{L^{p_2}} \implies L^{p_2}(\mathbb{P}) \subseteq L^{p_1}(\mathbb{P}).$$
Higher-order moments are strictly stronger constraints. On $\mathbb{R}$ with Lebesgue measure (infinite total mass), neither inclusion holds.

## 2.3 Convergence Hierarchy & Heavy-Tail Pitfalls

- **$X_n \xrightarrow{L^p} X$** implies $X_n \xrightarrow{\mathbb{P}} X$ (by Markov's inequality) and $X_n \xrightarrow{L^{p'}} X$ for $0 < p' < p$.
- **$X_n \xrightarrow{\text{a.s.}} X$** implies $X_n \xrightarrow{\mathbb{P}} X$, which implies **$X_n \xrightarrow{d} X$** (weak convergence).
- **Converse failures:** Convergence in distribution ($X_n \xrightarrow{d} X$) never implies convergence of moments without **uniform integrability** ($\sup_n \mathbb{E}[|X_n|\mathbf{1}_{|X_n| > M}] \to 0$ as $M \to \infty$). In particular, normalized sums of i.i.d. $\alpha$-stable variables converge in law ($S_N / N^{1/\alpha} \xrightarrow{d} S_\alpha$) while sample variances diverge in probability.

## 2.4 Differentiating Under the Integral Sign

To justify $\frac{d}{d\theta}\mathbb{E}[f(X, \theta)] = \mathbb{E}[\partial_\theta f(X, \theta)]$, we require a $\theta$-independent dominating random variable $G \in L^1(\mathbb{P})$ with $|\partial_\theta f(X, \theta)| \le G(X)$. When $X$ is $\alpha$-stable with $\alpha < 2$, quadratic losses $f(X, \theta) = (X - \theta)^2$ violate domination ($\mathbb{E}[|X|] = \infty$ if $\alpha \le 1$, $\mathbb{E}[X^2] = \infty$ for all $\alpha < 2$), motivating bounded score losses, log-absolute moments, FLOM ($p < \alpha$), and **characteristic-function** objectives (bounded by $|\varphi(t)| \le 1$ for *all* $\alpha \in (0, 2]$!).
