# 01 — Riemann-Liouville, Caputo & Mittag-Leffler Relaxation

For $\beta \in (0, 1]$, the Riemann-Liouville fractional integral is $I_0^\beta y(t) = \frac{1}{\Gamma(\beta)} \int_0^t (t - s)^{\beta - 1} y(s)\,ds$.
The Caputo derivative ${}^C D_t^\beta u(t) = I_0^{1-\beta} u'(t)$ uses classical initial conditions $u(0) = u_0$, making it standard for initial-value problems.
The linear relaxation problem ${}^C D_t^\beta u + \lambda u = 0$ has exact solution $u(t) = u_0 E_{\beta,1}(-\lambda t^\beta)$, where $E_{\beta,\gamma}(z) = \sum_{k=0}^\infty \frac{z^k}{\Gamma(\beta k + \gamma)}$ generalizes $e^z = E_{1,1}(z)$.
