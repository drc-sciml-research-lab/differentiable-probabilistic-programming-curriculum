# 2. Amortized Neural Posterior Estimation (NPE) & ABC

In `dpp_core.inference.prewrapped_sbi_harness`, we implement a clean, zero-external-dependency **Equinox + Optax NPE** amortizing $q_\phi(\theta \mid x)$ via negative log-likelihood:
$$\mathcal{L}(\phi) = \mathbb{E}_{(\theta, x) \sim p(\theta)p(x\mid\theta)}\!\left[-\log q_\phi(\theta \mid x)\right] \xrightarrow{\text{exact}} \mathbb{E}_x\bigl[\mathrm{KL}(p(\theta\mid x)\,\|\,q_\phi(\theta\mid x))\bigr] + \text{const}.$$
Unlike rejection ABC (which suffers the curse of dimensionality in 6D summary space), amortized NPE trains once in seconds and evaluates posterior draws for any new observation in milliseconds — making full SBC across $100+$ synthetic datasets fast on CPU.
