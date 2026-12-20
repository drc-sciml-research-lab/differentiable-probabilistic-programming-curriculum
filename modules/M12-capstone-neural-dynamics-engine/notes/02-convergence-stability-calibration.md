# 02 — Convergence, Stability & Calibration Gates

The unified verification suite validates four interlocking mathematical invariants:
1. **Autodiff (`M2`):** Matrix-free custom-VJP IFT matches complex-step derivative to `< 1e-9`.
2. **Stiffness (`M4`):** Explicit Euler blows up on Prothero-Robinson ($\lambda=100, \Delta t=0.05$) while L-stable `Kvaerno3` remains accurate (`< 1e-4`).
3. **Fractional memory (`M7`):** Zero-padded GL FFT matches $O(N^2)$ direct (`< 1e-11`), custom VJP matches finite differences (`< 1e-6`), and Stynes graded mesh lifts L1 order by `> 0.5`.
4. **Heavy-tailed stochastics (`M8`):** `jump_girsanov_guard` blocks invalid Wiener KL for $\alpha < 2$, and `ecf_flom_loss` retains finite gradients at $\alpha = 1.3$.
