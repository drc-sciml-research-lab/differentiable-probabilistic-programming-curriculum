# 3. Simulation-Based Calibration (SBC) & Blind Holdouts

A neural posterior can have tiny point-estimate MAE while being catastrophically **overconfident** (miscalibrated uncertainty!). **SBC** (Talts et al., 2018; Modrák et al., 2023) draws $\theta^* \sim p(\theta)$, simulates $x^* \sim p(x \mid \theta^*)$, draws $L$ posterior samples $\{\theta_\ell\}_{\ell=1}^L \sim q_\phi(\theta \mid x^*)$, and computes the rank $r = \sum_{\ell=1}^L \mathbf{1}_{\{\theta_\ell < \theta^*\}}$.
- If $q_\phi(\theta \mid x) = p(\theta \mid x)$ identically, $r$ is **exactly discrete uniform** on $\{0, 1, \dots, L\}$!
- U-shaped histogram $\implies$ **underdispersed / overconfident** posterior.
- Dome-shaped histogram $\implies$ **overdispersed / underconfident** posterior.
- Skewed histogram $\implies$ **systematic location bias**.
- Always pair SBC uniformity (KS/$\chi^2$) with empirical 50%/90% CI coverage and unseen **blind holdout** evaluation.
