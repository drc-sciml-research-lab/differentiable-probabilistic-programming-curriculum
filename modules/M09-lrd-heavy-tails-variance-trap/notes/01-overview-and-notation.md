# 01 — Overview, Motivation & Canonical Notation

## Why "The Variance Trap" Matters in Research

Empirical analyses of human EEG/MEG oscillation envelopes (Linkenkaer-Hansen et al., 2001), intracellular transport, financial returns, and cortical spike bursts frequently fit an $L^2$ fluctuation statistic (R/S, DFA with $q=2$, or Gaussian Whittle/periodogram slope) and report: *"$\hat{H} = 0.77 > 0.5$, therefore the system exhibits long-range dependence (LRD)!"*

When the underlying increments have **heavy tails** ($\mathbb{P}(|X| > x) \sim C x^{-\alpha}$ with $\alpha < 2$), **that inference is mathematically invalid**:
- For $\alpha = 1.3$, **pure i.i.d. $\alpha$-stable noise** (zero temporal memory!) has self-similarity index $H = 1/\alpha \approx 0.769$.
- Classical $L^2$ DFA ($q=2$) silently collapses onto $h(2) = 1/2$ because $q = 2 > \alpha$, masking the true scaling exponent while making **MF-DFA** report a curving $h(q)$ curve that looks like *multifractality* even though the process is strictly monofractal and i.i.d.
- Conversely, for **Linear Fractional Stable Motion (LFSM)** with true positive memory ($d > 0$, e.g., $\alpha = 1.4, H = 0.80$), classical $L^2$ DFA measures $h(2) = d + 1/2 \approx 0.586$ — drastically underestimating $H = 0.80$.

## Canonical Notation (Aligned to `curriculum/dag.yaml`)

| Symbol | Domain | Definition |
| :--- | :--- | :--- |
| $\alpha$ | $(0, 2]$ | Lévy stability index in **Nolan's $S^0$ parameterisation** (continuous across $\alpha=1$; at $\alpha=2, \gamma=1$, $X \sim \mathcal{N}(0, 2)$) |
| $H$ | $(0, 1)$ | Self-similarity (Hurst) exponent: $X(ct) \stackrel{d}{=} c^H X(t)$ |
| $d$ | $(-1/\alpha, 1-1/\alpha)$ | **Memory parameter** $d = H - 1/\alpha$ (distinct from $H$ whenever $\alpha < 2$) |
| $q$ | $\mathbb{R}$ | MF-DFA fluctuation moment order |
| $p$ | $(0, \infty)$ | Integrability / Besov $B^s_{p,q}$ moment order (finite iff $p < \alpha$) |
| $s$ | $\mathbb{R}$ | Fractional Sobolev–Slobodeckij / Besov smoothness order ($s < H$ a.s. under $p < \alpha$) |
| $Y_t$ | $\mathbb{R}$ | Integrated profile $Y_t = \sum_{i=1}^t (x_i - \bar{x})$ of increment series $x_1, \dots, x_N$ |

> **Core Discipline:** Never report $\hat{H}$ alone. Always estimate and separate **(i) tail stability $\alpha$**, **(ii) self-similarity $H$**, and **(iii) temporal memory $d = H - 1/\alpha$** (e.g., via random shuffling + robust wavelet/FLOM estimators).
