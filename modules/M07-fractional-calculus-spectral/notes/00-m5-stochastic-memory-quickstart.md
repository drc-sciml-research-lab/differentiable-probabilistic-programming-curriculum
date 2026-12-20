# M5 Quickstart Primer — Stochastic Memory & fBm (SciML Track Bypass)

This primer satisfies `primer:M5_stochastic_memory_and_fbm_quickstart` for `sciml_modeling` learners bypassing `M5`:

- **Power-law memory vs. heavy tails:** Keep the Hurst exponent $H \in (0, 1)$ (temporal self-similarity), the Lévy stability index $\alpha \in (0, 2]$ (tail heaviness, $\mathbb{E}[|X|^p]<\infty \iff p<\alpha$), and the fractional calculus derivative order $\beta \in (0, 1]$ strictly separate.
- **Connection to fractional operators:** Fractional Brownian motion (fBm) is the Riemann-Liouville / Mandelbrot-van Ness fractional integral of Gaussian white noise of order $H - 1/2$, while Caputo relaxation equations ${}^C D_t^\beta u + \lambda u = 0$ produce algebraic Mittag-Leffler decay $E_\beta(-\lambda t^\beta) \sim t^{-\beta}$ rather than exponential decay.
