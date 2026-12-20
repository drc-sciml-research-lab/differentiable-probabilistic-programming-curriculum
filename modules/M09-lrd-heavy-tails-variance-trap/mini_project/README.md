# M9 Mini Research Project — The $(H, \alpha)$ Variance-Trap Benchmark Atlas

## Research Question (CURE-Aligned)

*Across realistic heavy-tailed and trended regimes, exactly where do classical $L^2$ scaling estimators fail, where do wavelet log-absolute and Besov/FLOM estimators remain unbiased, and how strongly can random shuffling discriminate true long memory ($d > 0$) from pure tail heaviness ($d = 0, \alpha < 2$)?*

## Experimental Protocol

Build a `jax.vmap`-vectorised benchmark grid (CPU `float64`, typed `jax.random.key`, series length $N \ge 2048$, $R \ge 16$ Monte Carlo replicates per cell):

- **Grid:** $\alpha \in \{1.1, 1.3, 1.5, 1.8, 2.0\} \times d \in \{0.0, +0.15, -0.15\}$ (clamping $H = d + 1/\alpha \in (0.1, 0.9)$).
- **Regimes (4 conditions):**
  1. **Clean LFSM / fGn**
  2. **Linearly trended** ($x_t \leftarrow x_t + 0.02 \cdot (t - N/2)$)
  3. **Outlier-contaminated** (1% additive spikes of magnitude $\pm 25$)
  4. **Shuffled null** (random permutation destroying $d$)
- **Estimators scored:** Classical DFA-1 ($q=2$), MF-DFA ($q=0.5, 4.0$), `db3` log-absolute wavelet, Besov/FLOM (`p = 0.6`), and an optional small Equinox 1D-CNN baseline predicting $(H, \alpha)$ trained on synthetic LFSM.

## Required Deliverables

- [ ] Reproducible script producing heatmap tables + deterministic SHA-256 grid checksum.
- [ ] Passing `modules/M09-lrd-heavy-tails-variance-trap/tests/test_m09.py`.
- [ ] Completed report using [`report_template.md`](report_template.md), including **negative results / finite-sample bias boundaries** (e.g., where truncation error in `sample_lfsn_fft` or extreme outliers bias even `db3`).
- [ ] Self-audit scored against [`../assessments/rubrics/default_rubric.yaml`](../assessments/rubrics/default_rubric.yaml) *after* calibrating on [`../assessments/rubrics/calibrated_exemplars.md`](../assessments/rubrics/calibrated_exemplars.md).
