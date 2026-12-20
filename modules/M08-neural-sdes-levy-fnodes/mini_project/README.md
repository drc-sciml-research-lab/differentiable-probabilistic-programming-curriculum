# M8 Mini-Project — Anomalous Diffusion Ablation (`NeuralSDE` vs. `LevyNeuralSDE` vs. `CaputoFNODE`)

Execute and critique the unified Equinox + Diffrax stochastic dynamics ablation in `src/dpp_core/neural_dynamics.py`:

1. Verify coupled antithetic Euler-Maruyama strong (~0.5) and weak (~1.0) orders on GBM.
2. Demonstrate `jump_girsanov_guard` rejection and verify finite `jax.grad` of `ecf_flom_loss` at $\alpha = 1.3 < 2$.
3. Benchmark `NeuralSDE`, `LevyNeuralSDE` ($\Delta t^{1/\alpha}$ Nolan $S^0$ jumps), and graded-L1 `CaputoFNODE` on heavy-tailed anomalous diffusion.

Submit using `report_template.md` matching all five required rubric sections.
