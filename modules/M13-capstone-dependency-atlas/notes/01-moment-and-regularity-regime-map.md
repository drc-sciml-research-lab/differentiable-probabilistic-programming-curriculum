# 1. Moment & Regularity Regime Map (`moment_and_regularity_regime_map`)

Across the **Regularity & Criticality Diagnostics Track**, every empirical estimator obeys two coupled thresholds:
- **Moment finiteness (`M1`):** $\mathbb{E}[|X|^p] < \infty \iff p < \alpha$.
- **Regularity convergence (`M3`/`M5`):** $\mathbb{E}\bigl[[L_{H,\alpha}]_{W^{s,p}}^p\bigr] < \infty \iff s < H \land p < \alpha$.
- **Variance-trap crossover (`M9`):** MF-DFA and Besov/FLOM bend onto $h(q) = H - 1/\alpha + 1/q$ for $q > \alpha$, turning mono-self-similar LFSM into spurious multifractality under $L^2$ DFA.

The Dependency Atlas benchmarks Classical $L^2$ DFA, `db3` log-absolute wavelet, Besov/FLOM ($p=0.6$), Shuffle $\hat{d}$, and an Equinox neural summary-fusion estimator side by side under pure LFSM, linear trends, and 1% additive outliers.
