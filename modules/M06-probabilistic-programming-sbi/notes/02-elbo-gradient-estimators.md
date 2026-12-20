# 2. Variational ELBO Gradients: Pathwise vs. Score-Function

Maximizing $\mathrm{ELBO}(\phi) = \mathbb{E}_{q_\phi(z)}[\log p(z, x) - \log q_\phi(z)]$ admits two Monte Carlo gradient estimators:
1. **Pathwise (reparameterization):** Write $z = g_\phi(\varepsilon)$, giving $\nabla_\phi \mathrm{ELBO} = \mathbb{E}_\varepsilon[\nabla_\phi(\log p(g_\phi(\varepsilon)) - \log q_\phi(g_\phi(\varepsilon)))]$. Exploits target curvature $\nabla_z \log p$ directly for orders-of-magnitude lower variance!
2. **Score-function (REINFORCE):** $\mathbb{E}_{q_\phi}[\nabla_\phi \log q_\phi(z) \cdot (\log p(z) - \log q_\phi(z))]$. Works even for discrete latent variables, but exhibits far higher variance unless paired with control variates.
