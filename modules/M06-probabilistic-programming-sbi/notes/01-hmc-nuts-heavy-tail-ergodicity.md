# 1. HMC / NUTS & Heavy-Tail Geometric Ergodicity

Hamiltonian Monte Carlo (HMC) and NUTS simulate Hamiltonian trajectories $H(q, p) = U(q) + \frac{1}{2}p^\top M^{-1} p$ where $U(q) = -\log p(q)$.
- **Light tails ($U(q) \propto |q|^\beta$, $\beta \in [1, 2]$):** Livingstone et al. (2019) prove geometric ergodicity for HMC.
- **Heavy tails (e.g., Cauchy $U(q) = \log(1 + q^2)$):** The gradient force $\|\nabla U(q)\| \sim 2/|q| \to 0$ in the far tail! Trajectories drift endlessly without turning back, inflating leapfrog integration steps and breaking geometric ergodicity (slow recovery, wild autocorrelation).
