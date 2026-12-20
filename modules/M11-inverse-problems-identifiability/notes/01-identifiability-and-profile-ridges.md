# 1. Structural Identifiability & Profile-Likelihood Ridges

When inverting $(\sigma, H, \alpha)$ from neural time series, **missing the right summary statistics makes the inverse problem structurally unidentifiable**:
- Using only `[sigma_mr, dfa_q2]` gives `dfa_q2 ≈ min(H, H - 1/alpha + 0.5)`. Whenever $\alpha < 2$, infinitely many $(H, \alpha)$ pairs along the level curve $d = H - 1/\alpha = \text{const}$ achieve identical likelihood!
- Adding **heavy-tail-aware summaries** — `db3` log-absolute wavelet $\hat{H}$, shuffled $\hat{H}_{\text{shuf}} \approx 1/\alpha$, memory $\hat{d} = \hat{H} - \hat{H}_{\text{shuf}}$, and Besov/FLOM crossover gap — breaks the degeneracy and shrinks the $\Delta\mathrm{NLL} \le 2.0$ profile-likelihood confidence set dramatically.
