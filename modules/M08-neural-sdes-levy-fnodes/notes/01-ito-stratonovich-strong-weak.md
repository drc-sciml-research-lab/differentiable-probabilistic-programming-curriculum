# 01 — Itô vs. Stratonovich & Strong/Weak Convergence

Euler-Maruyama converges to the Itô SDE solution with **strong** $L^2$ order $0.5$ ($\sqrt{\mathbb{E}[|X_T^{\Delta t} - X_T|^2]} = O(\Delta t^{1/2})$) and **weak** distributional order $1.0$ ($|\mathbb{E}[\phi(X_T^{\Delta t})] - \mathbb{E}[\phi(X_T)]| = O(\Delta t)$).
Measuring strong order requires **coupling** coarse and fine increments drawn from the same Brownian path $W$, while antithetic pairs $(dW, -dW)$ reduce Monte Carlo variance in weak-error estimates.
