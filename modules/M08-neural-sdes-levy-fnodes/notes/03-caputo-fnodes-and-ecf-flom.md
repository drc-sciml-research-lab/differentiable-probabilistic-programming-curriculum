# 03 — Caputo fNODEs & Smooth ECF/FLOM Training Losses

A deterministic Caputo fNODE ${}^C D_t^\beta u + \lambda u = f_\theta(t)$ integrated on a Stynes graded mesh captures algebraic temporal memory ($\beta \in (0, 1]$) without generating jump variability.
To fit heavy-tailed distributions ($\alpha < 2$) where $L^2$/MSE loss explodes, pair the bounded Empirical Characteristic Function (ECF) loss with a smoothed Fractional Lower-Order Moment (FLOM): $\mathbb{E}[(X^2 + \varepsilon^2)^{p/2}]$ for $p < \alpha$.
