# M3 Calibrated Grading Exemplars

## Exemplar A — Gold Standard (1.00)
- Proves $K_p = 2^{1/p - 1}$ sharply and illustrates non-convexity of the $\ell^{0.5}$ ball.
- Implements circularly padded `lax.conv_general_dilated` DWT conserving Parseval energy to `< 1e-13` for both `haar` and `db3`.
- Recovers $s^*(p) \approx \gamma$ on Weierstrass $W_\gamma$ independently of $p$ and $s^*(p) \approx 1/p$ on a piecewise-smooth jump across $p \in \{0.5, 1.0, 2.0\}$.
- Verifies finite AD gradients for $p = 0.6$ using `eps`-smoothed `logsumexp`.

## Exemplar B — Subtly Flawed (0.55 — Fails Mastery Gate)
- Uses zero-padded `SAME` convolution, introducing ~1–5% Parseval energy drift at boundaries.
- Applies $L^2$ ($p = 2$) regularity slope exclusively and concludes a jump discontinuity has smoothness $0.5$ in *all* Besov spaces.
- Omits `eps` smoothing in `|d|**0.5`, causing `NaN` gradients on zero wavelet coefficients of polynomial segments.
