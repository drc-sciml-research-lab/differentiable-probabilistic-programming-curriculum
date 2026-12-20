# 1. Stiffness, A-Stability & L-Stability

Consider the Dahlquist test equation $y' = \lambda y$ with $\operatorname{Re}(\lambda) < 0$. A one-step method yields $y_{n+1} = R(\lambda h) y_n$.
- **Explicit Euler:** $R(z) = 1 + z$, stable iff $|1 + z| \le 1$ (real axis: $h \le 2/|\lambda|$!). On the Prothero–Robinson test ODE $y' = -\lambda(y - \cos t) - \sin t$ with $\lambda = 100$ and $h = 0.05$, $|1 - 5| = 4 > 1$ triggers exponential blowup.
- **A-stable:** $|R(z)| \le 1$ on the entire left half-plane $\operatorname{Re}(z) \le 0$.
- **L-stable:** A-stable AND $\lim_{\operatorname{Re}(z) \to -\infty} R(z) = 0$ (damps fast stiff transients immediately, e.g., `diffrax.Kvaerno3`).
