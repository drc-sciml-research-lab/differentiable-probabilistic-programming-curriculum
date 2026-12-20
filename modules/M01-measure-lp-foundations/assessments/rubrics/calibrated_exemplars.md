# M1 Calibrated Grading Exemplars

## Exemplar A — Gold Standard (Weighted Score: 1.00 / 3.0 per criterion)
- Explicitly writes $|X|^p = \int_0^\infty p t^{p-1} \mathbf{1}_{\{|X| > t\}}\,dt$, cites **Tonelli's theorem** for non-negative integrands, splits at $t_0 > 0$, proves finiteness for $p < \alpha$, harmonic divergence at $p = \alpha$, and polynomial divergence for $p > \alpha$.
- Verifies Nolan $S^0$ $\alpha = 2, \gamma = 1 \implies \mathcal{N}(0, 2)$ (not $\mathcal{N}(0, 1)$), achieves `< 1e-6` PDF/CDF error via both midpoint Gil-Pelaez and centered FFT in `float64`, and demonstrates `ValueError` under `float32`.
- Confirms finite `jax.grad` at $\alpha = 1.0, \beta = 0.7$ via double-where masking.
- Documents Hill bias-variance trade-off when including the distribution core vs. too few extreme order statistics.

## Exemplar B — Subtly Flawed (Weighted Score: 0.58 — Fails Mastery Gate)
- Uses Fubini instead of Tonelli without addressing non-negativity, claiming $\mathbb{E}[|X|^p] < \infty$ for $p \le \alpha$ (missing the harmonic boundary $p = \alpha$).
- Matches `alpha=2, scale=1` against standard normal $\mathcal{N}(0, 1)$, misdiagnosing the $\sqrt{2}$ discrepancy as quadrature error.
- Passes unmasked `jnp.where(alpha == 1.0, ...)` without checking reverse-mode gradients at $\alpha = 1$.
