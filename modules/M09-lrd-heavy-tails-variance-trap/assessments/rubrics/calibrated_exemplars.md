# Calibrated Rubric Exemplars for Solo Self-Assessment (M9)

> **Pedagogical Note (Falchikov & Goldfinch, 2000):** Solo learners calibrate rubric judgment far more accurately when they score **two annotated exemplars** (one gold-standard, one subtly flawed) *before* auditing their own submission. Score each exemplar on the `0–3` scale against [`default_rubric.yaml`](default_rubric.yaml), then reveal the instructor notes.

---

## Exemplar A — Gold Standard (Target Score: 2.9 / 3.0 = 96.7%)

- **Claim & Math:** Defines Nolan $S^0$ explicitly, derives $p < \alpha$ moment boundary, derives $h(q) = H$ ($q \le \alpha$) vs. $h(q) = H - 1/\alpha + 1/q$ ($q > \alpha$) explicitly handling $q = 0$ and giant-jump scaling $M_N \asymp N^{1/\alpha}$, and states that `db3` kills linear trends in $x_t$ because integration makes them quadratic in $Y_t$.
- **Numerics & Code:** Uses `JAX_ENABLE_X64=1`, typed `jax.random.key`, double-`jnp.where` at $\alpha = 1$, midpoint LFSM grid, `padding="VALID"` in `lax.conv_general_dilated`, and passes all 6 checks in `tests/test_m09.py` with logged SHA-256 grid checksum and runtime metadata (`jax 0.12.1`, CPU).
- **Failure Audit:** Shows a 2D $(H, \alpha)$ heatmap clearly contrasting $L^2$ DFA bias ($d + 1/2$) against `db3` log-absolute wavelet bias, explicitly notes finite-sample truncation error at extreme $H > 0.85$ / small $\alpha < 1.1$, and includes a **shuffle test** separating true memory $d$ from $1/\alpha$.
- **Instructor Score Breakdown:** Rigour `3` · Code `3` · Failure Audit `3` · Clarity `2.5` (could add Monte Carlo CI width bands around $\hat{h}(q)$).

---

## Exemplar B — Subtly Flawed (Target Score: 1.55 / 3.0 = 51.7% — FAILS 80% Gate)

- **Claim & Math:** Mentions *"heavy-tailed noise breaks DFA"* and plots a curving $\hat{h}(q)$ for $\alpha = 1.3$ i.i.d. data, correctly showing $\hat{h}(2) \approx 0.51$. **Flaw 1:** Omits the $d$ term in the general crossover formula, asserting $h(q) = 1/q$ for *all* heavy-tailed time series even when $d \neq 0$.
- **Numerics & Code:** Uses `float32` and legacy `jax.random.PRNGKey(0)` with the same key reused between original and shuffled draws. **Flaw 2:** Applies `haar` wavelet with `padding="SAME"` and claims trend invariance without testing a linear trend!
- **Failure Audit:** Reports mean $\hat{H}$ across 10 seeds with standard Gaussian $\pm 1.96 s/\sqrt{10}$ error bars for $\alpha = 1.2$ (invalid infinite-variance CLT!). **Flaw 3:** No negative-results or limitations section.
- **Instructor Score Breakdown:** Rigour `1.5` · Code `2` · Failure Audit `1` · Clarity `2` → **Weighted = `0.35(1.5)+0.30(2)+0.20(1)+0.15(2) = 1.625/3.0 = 54.2%` (Retry required).**
