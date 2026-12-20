# 02 — Lévy-SDEs & Why Brownian Girsanov Fails on Jumps

An $\alpha$-stable Lévy increment over step $\Delta t$ scales as $\Delta t^{1/\alpha}$ (generalizing Brownian $\Delta t^{1/2}$ at $\alpha = 2$).
In Nolan's $S^0$ parameterization, `sample_alpha_stable` stays continuous across $\alpha = 1$.
Standard Brownian Neural SDE training relies on Girsanov's theorem for path-space KL, which requires absolute continuity with respect to Wiener measure.
For jump-driven or $\alpha < 2$ dynamics, paths have discontinuous jumps and are singular w.r.t. Wiener measure — hence `jump_girsanov_guard` explicitly raises `ValueError`.
