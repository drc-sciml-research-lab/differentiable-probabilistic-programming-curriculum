# M5 Calibrated Grading Exemplars

## Exemplar A — Gold Standard (1.00)
- Proves $\mathbb{E}[[L_{H,\alpha}]_{W^{s,p}}^p] < \infty \iff s < H \land p < \alpha$ via Tonelli + self-similarity + layer cake.
- Passes ECF GoF across $\alpha \in \{0.8, 1.0, 1.5, 2.0\}$ and nonzero $\beta$, matches fBm covariance across $H \in \{0.3, 0.5, 0.75\}$, and contrasts stable FLOM ($p < \alpha$) vs. drifting second moment ($p = 2$).
- Uses midpoint grid + `ell^alpha` normalization in `sample_lfsn_fft` and double-where masking in Nolan $S^0$.

## Exemplar B — Subtly Flawed (0.56 — Fails Mastery Gate)
- Reports `d = H - 0.5` for `alpha = 1.3` (confusing self-similarity with memory).
- Uses Euclidean `ell^2` normalization on the LFSM kernel, producing distorted marginal scales.
- Computes sample autocovariance at `alpha = 1.3` without warning or codifference alternative.
