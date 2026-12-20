# 02 — Theory, Derivations & Proofs

## 1. Moment-Existence Boundary ($p < \alpha$)

Let $X \sim S_\alpha(\beta, \gamma, \delta)$ in Nolan's $S^0$ parameterisation with $\alpha \in (0, 2)$. By the regular-variation tail law $\mathbb{P}(|X| > t) \sim C_{\alpha,\beta,\gamma} t^{-\alpha}$ as $t \to \infty$ (Samorodnitsky & Taqqu, 1994; Nolan, 2020), Tonelli's layer-cake identity gives:
$$\mathbb{E}[|X|^p] = p \int_0^\infty t^{p-1} \mathbb{P}(|X| > t)\,dt.$$
For large $t$, the integrand behaves as $t^{p - \alpha - 1}$, which is integrable at $\infty$ **if and only if** $p - \alpha - 1 < -1 \iff p < \alpha$.
- Variance ($p = 2$) is **infinite** for every $\alpha < 2$.
- Mean ($p = 1$) fails to exist for $\alpha \le 1$.
- **Consequence for empirical moments:** Sample covariance, autocorrelation, and $L^2$ fluctuation variances fail to converge to deterministic finite limits for $\alpha < 2$; classical Gaussian confidence intervals are invalid (Mikosch et al., 1995; Kokoszka & Taqqu, 1996).

## 2. Linear Fractional Stable Motion (LFSM) & $d$ vs. $H$ Separation

A symmetric $\alpha$-stable LFSM with self-similarity $H \in (0, 1)$ and stability $\alpha \in (0, 2]$ is defined via the moving-average integral:
$$X(t) = \int_{-\infty}^{\infty} \Big[(t - u)_+^{H - 1/\alpha} - (-u)_+^{H - 1/\alpha}\Big]\, dZ_\alpha(u), \qquad d := H - \frac{1}{\alpha},$$
where $Z_\alpha$ is a symmetric $\alpha$-stable Lévy motion. Using scaling of $dZ_\alpha(cu) \stackrel{d}{=} c^{1/\alpha} dZ_\alpha(u)$, substituting $u = cv$ gives:
$$X(ct) \stackrel{d}{=} c^{d} \cdot c^{1/\alpha} X(t) = c^{H} X(t).$$
Notice the **two separate sources of $H$**:
- **Memory ($d$):** kernel decay $(t-u)_+^d - (-u)_+^d$. At **$d = 0$** ($H = 1/\alpha$), the kernel collapses to the indicator $\mathbf{1}_{[0,t]}(u)$ and the increments $\Delta X_t = X(t+1) - X(t)$ are **strictly i.i.d. $\alpha$-stable**.
- **Tail heaviness ($1/\alpha$):** self-similarity of the driving Lévy measure. Even at zero memory ($d = 0$), heavy tails force $H = 1/\alpha > 1/2$ for all $\alpha < 2$!

**Shuffling Theorem:** Let $\pi$ be a uniformly random permutation of $\{1, \dots, N\}$ applied to increments $x_1, \dots, x_N$. Permutation destroys all temporal correlation ($d_{\text{shuf}} = 0$) while leaving the marginal $\alpha$-stable distribution unchanged. Therefore, the integrated shuffled series has self-similarity:
$$H_{\text{shuffled}} = \frac{1}{\alpha}, \qquad \text{and hence} \qquad d = H_{\text{orig}} - H_{\text{shuffled}}.$$

## 3. Exact Proof Sketch: MF-DFA Heavy-Tail Crossover (Theory Gate)

Consider LFSM increments $x_1, \dots, x_N$ of length $N$ with parameters $(H, \alpha)$ and $d = H - 1/\alpha$. Partition the integrated profile $Y_t = \sum_{i=1}^t (x_i - \bar{x})$ into $N_s = \lfloor N/s \rfloor$ non-overlapping segments of length $s$ (forward and backward, $2N_s$ total). After polynomial detrending on segment $\nu$, denote the segment RMS fluctuation $F(\nu, s) = \left(\frac{1}{s}\sum_{t \in I_\nu} (Y_t - \hat{P}_\nu(t))^2\right)^{1/2}$, and define:
$$F_q(s) = \left(\frac{1}{2N_s} \sum_{\nu=1}^{2N_s} F(\nu, s)^q\right)^{1/q} \quad (q \neq 0), \qquad F_0(s) = \exp\!\left(\frac{1}{4N_s}\sum_{\nu=1}^{2N_s} \ln F(\nu, s)^2\right).$$

**Case A: Finite-moment regime ($q < \alpha$).** By $H$-self-similarity of detrended LFSM paths, $F(\nu, s) \stackrel{d}{=} s^H F(\nu, 1)$, and $\mathbb{E}[F(\nu, 1)^q] < \infty$. By the Law of Large Numbers (as $N_s \to \infty$):
$$F_q(s) \approx s^H \big(\mathbb{E}[F(\nu, 1)^q]\big)^{1/q} \propto s^H \implies \boxed{h(q) = H \quad (q \le \alpha)}.$$
*(At $q = 0$, $\mathbb{E}[|\ln F(\nu, 1)|] < \infty$ holds for all $\alpha > 0$, giving $h(0) = H$.)*

**Case B: Extreme-value / divergent-moment regime ($q > \alpha$).** Now $\mathbb{E}[F(\nu, 1)^q] = \infty$, so the sum $\sum_{\nu=1}^{2N_s} F(\nu, s)^q$ is dominated by the **single largest fluctuation** across all $2N_s$ segments! What is the size of the largest driving jump $\max_{1 \le i \le N} |Z_i|$ inside the entire series of length $N$?
By extreme-value theory for regularly varying $\alpha$-stable variables:
$$M_N := \max_{1 \le i \le N} |Z_i| \stackrel{d}{\asymp} N^{1/\alpha}.$$
Inside the segment $\nu^\star$ containing that giant jump (size $\sim N^{1/\alpha}$), the moving-average kernel contributes a step/cusp of scale $s^{d}$ relative to unit spacing (since the local detrended energy integrates the kernel response over window $s$):
- Wait — check carefully for $d = 0$ (i.i.d. $\alpha$-stable, Kantelhardt et al. 2002 Eq. 27): a single giant jump of height $M_N \sim N^{1/\alpha}$ inside a segment of length $s$ creates a step profile of height $M_N$ persisting across $O(s)$ samples inside that segment, so $F(\nu^\star, s) \asymp M_N \sim N^{1/\alpha}$ *(independent of $s$!)*. Plugging into $F_q(s)$:
  $$F_q(s) \asymp \left(\frac{1}{2N_s} M_N^q\right)^{1/q} = (2N)^{-1/q} \cdot s^{1/q} \cdot N^{1/\alpha} \propto s^{1/q}.$$
- For general LFSM ($d = H - 1/\alpha$): a giant jump of height $M_N \sim N^{1/\alpha}$ excites the fractional kernel over window $s$, producing $F(\nu^\star, s) \asymp s^d M_N = s^{H - 1/\alpha} N^{1/\alpha}$ (note: this recovers $M_N$ at $d = 0$, and $s^H$ when weighted against $N_s^{-1/q}$ at $q = \alpha$: $(s/N)^{1/\alpha} s^{H-1/\alpha} N^{1/\alpha} = s^H$!). Plugging into $F_q(s)$:
  $$F_q(s) \asymp \left(\frac{s}{2N}\right)^{1/q} \cdot s^{H - 1/\alpha} N^{1/\alpha} = 2^{-1/q} N^{1/\alpha - 1/q} \cdot s^{H - 1/\alpha + 1/q}.$$
Taking $\log_2$ slope with respect to $\log_2 s$ yields the **exact piecewise crossover**:
$$\boxed{h(q) = \begin{cases} H & \text{if } q \le \alpha, \\ H - \dfrac{1}{\alpha} + \dfrac{1}{q} = d + \dfrac{1}{q} & \text{if } q > \alpha. \end{cases}}$$

**Immediate Corollaries:**
1. **i.i.d. $\alpha$-stable ($H = 1/\alpha, d = 0$):** recovers Kantelhardt et al. (2002) Eq. (27): $h(q) = 1/\alpha$ ($q \le \alpha$), $h(q) = 1/q$ ($q > \alpha$). In particular, classical $L^2$ DFA gives **$h(2) = 1/2$**, hiding the heavy tail completely!
2. **Continuous hinge at $q = \alpha$:** both branches equal $H$ at $q = \alpha$ (checked by property-based Hypothesis tests in `tests/test_dpp_core.py`).
3. **Why MF-DFA looks "multifractal":** $h(q)$ decreases smoothly from $H$ to $d$ as $q \to \infty$ — mimicking genuine multifractality purely from infinite variance (Baruník & Krištoufek, 2010).

## 4. Wavelet Log-Absolute & Besov / FLOM Estimators

Under an orthonormal Daubechies-3 (`db3`, 3 vanishing moments) discrete wavelet transform of the integrated profile $Y_t$ (so **quadratic trends in $Y_t$ / linear trends in $x_t$ are annihilated identically**):
$$d_{j,k} \stackrel{d}{=} 2^{j(H + 1/2)} d_{0,k}, \qquad n_j \approx N / 2^j.$$
- **Log-absolute wavelet estimator (Stoev, Pipiras & Taqqu, 2002):** Since $\mathbb{E}[|\ln |Z_\alpha||] < \infty$ for **all** $\alpha > 0$,
  $$\mathbb{E}[\log_2 |d_{j,k}|] = j\!\left(H + \frac{1}{2}\right) + C \implies \hat{H}_{\text{wav}} = \widehat{\text{slope}}_j\!\left(\overline{\log_2 |d_j|}\right) - \frac{1}{2}$$
  is unbiased for **every** $\alpha \in (0, 2]$ without needing prior knowledge of $\alpha$!
- **Besov / FLOM wavelet norm estimator ($B^s_{p,q}$):** For mean per-level norm $N_j(p) = \left(\frac{1}{n_j}\sum_{k=1}^{n_j} |d_{j,k}|^p\right)^{1/p}$, the exact same extreme-value argument with $n_j = N/2^j$ gives:
  $$N_j(p) \propto 2^{j(s^*(p) + 1/2)}, \qquad s^*(p) = \begin{cases} H & p \le \alpha, \\ H - \dfrac{1}{\alpha} + \dfrac{1}{p} & p > \alpha. \end{cases}$$
  Notice that for $\alpha \le 1$, choosing $p < \alpha$ forces $p < 1$ (**quasi-Banach geometry** — convexity and the triangle inequality fail, replaced by $p$-subadditivity $\|x+y\|^p \le \|x\|^p + \|y\|^p$).
