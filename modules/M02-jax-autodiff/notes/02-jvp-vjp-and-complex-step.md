# 2. JVP, VJP & Complex-Step Verification

For $f: \mathbb{R}^n \to \mathbb{R}^m$:
- **Forward-mode AD (`jvp`):** Computes $J v$ in one pass — optimal when $n \ll m$ (e.g., parameter sensitivities of PDE trajectories).
- **Reverse-mode AD (`vjp`):** Computes $u^\top J$ in one pass — optimal when $m \ll n$ (e.g., scalar loss gradients $\nabla_\theta \mathcal{L}$).
- **Complex-step verification:** For real-analytic functions without non-holomorphic branches (`abs`, `max`, `ReLU`),
  $$f'(x) = \frac{\operatorname{Im}[f(x + i h)]}{h} + O(h^2)$$
  avoids subtractive cancellation entirely and matches `jax.grad` to `~1e-15` in `float64` (`dpp_core.testing.complex_step_grad`).
