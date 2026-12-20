# 03 — Failure Modes & Numerical Engineering Pitfalls

## Four Canonical Failure Regimes

| Regime | What Breaks | Observable Symptom | Valid Remedy |
| :--- | :--- | :--- | :--- |
| **1. Pure i.i.d. $\alpha$-stable ($\alpha < 2, d = 0$)** | Classical $L^2$ DFA ($q=2$), Gaussian Whittle/periodogram CIs, naive MF-DFA interpretation | DFA reports $h(2) \approx 0.50$; MF-DFA curves downward for $q > \alpha$ ("spurious multifractality"); wavelet log-abs reports $H \approx 1/\alpha > 0.5$ | **Shuffle test**: $\hat{H}_{\text{orig}} \approx \hat{H}_{\text{shuf}} \approx 1/\alpha \implies \hat{d} \approx 0$ (flags false LRD) |
| **2. True LFSM ($d \neq 0, \alpha < 2$)** | Classical $L^2$ DFA ($q=2$) & $L^2$ Abry–Veitch wavelet | Reports $h(2) = d + 1/2 \neq H$ (e.g., $\alpha=1.4, H=0.80 \implies h(2) \approx 0.586$, severely underestimating $H$) | Log-absolute `db3` wavelet or Besov/FLOM with $p < \alpha$; report $(\hat{H}, \hat{\alpha}, \hat{d})$ jointly |
| **3. Polynomial Trend Contamination** | Unfiltered variance/ACF, low-order detrending (e.g., Haar wavelet with only 1 vanishing moment, DFA-0) | Artificial upward bias toward $H \to 1$ at large scales | **`db3` wavelet (3 vanishing moments)** on $Y_t$ kills linear trends in $x_t$ identically (higher-order trends require higher vanishing moments or DFA-$m$) |
| **4. Additive Heavy-Tail Outliers** | Sample variance, linear MSE regression, high-$q$ MF-DFA ($q \ge 2$) | Single spike drags $F_q(s)$ slope to $1/q$ across all scales (and can induce artificial downward tilt) | Lower-order FLOM ($p < 1$), log-absolute wavelet median/mean, outlier injection sensitivity audit in mini-project |

## JAX & `float64` Numerical Pitfalls Specific to M9

1. **Discontinuous `S^1` parameterisation at $\alpha = 1$:** Never use `S^1` (`tan(pi*alpha/2)` blows up). Always use **Nolan's $S^0$** with the double-`jnp.where` guard (`src/dpp_core/processes.py`) so `jax.grad` stays finite at $\alpha = 1$.
2. **`0^d` singularity in LFSM kernel when $d < 0$:** Evaluating $u^d$ on a grid starting at $u = 0$ yields `inf`/`NaN` for antipersistent or heavy-tailed $H < 1/\alpha$ regimes. Use a midpoint grid $u_j = (j + 0.5)/m$ and guard $(u-1)_+^d$ with `jnp.where(u > 1, u - 1, 1.0)`.
3. **Sub-differentiable `|d|` and `sqrt(0)`:** Inside `log(|d|)` and `(mean |d|^p)^{1/p}`, use `jnp.sqrt(d * d + 1e-30)` and `logsumexp` under `JAX_ENABLE_X64=1` so reverse-mode AD through `estimate_besov_flom_hurst` never produces `NaN` gradients on zero wavelet coefficients (e.g., constant/quadratic inputs).
4. **Finite-sample `db3` boundary contamination:** Always use `padding="VALID"` in `lax.conv_general_dilated` so wraparound jumps do not masquerade as high-frequency singularities.
5. **Typed PRNG keys:** Never reuse a key between original and shuffled draws or across `(H, alpha)` grid cells; always split via `jax.random.split` / `fold_in`.
