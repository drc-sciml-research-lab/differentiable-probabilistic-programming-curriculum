# 3. Diffrax Adjoints: Discretize-Then-Optimize vs. Backsolve

1. **`RecursiveCheckpointAdjoint()` (default in Diffrax):** Discretize-then-optimize with $O(\log N)$ binomial checkpointing. Produces **exact discrete gradients** of the forward solver without reverse-time blowup!
2. **`BacksolveAdjoint()` (Neural ODE paper, Chen et al. 2018):** Optimize-then-discretize — integrates the augmented ODE backward from $t_1$ to $t_0$. Fast modes $e^{-\lambda t}$ flip into **exponentially growing** modes $e^{+\lambda (t_1 - t)}$ backward in time (Gholami et al. 2019; Kim et al. 2021), causing gradient bias and instability on stiff systems.
3. **`ImplicitAdjoint()`:** For steady-state equilibrium problems (`t1 = jnp.inf`, `diffrax.steady_state_event()`), differentiates through the root condition $f(y^*, \theta) = 0$ via the Implicit Function Theorem from `M2`!
