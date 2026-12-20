# Calibrated Rubric Exemplars — M8

## Score 3 (Exemplary)
- Reproduces Euler-Maruyama strong ($0.5$) and weak ($1.0$) orders on coupled antithetic GBM paths in `float64`.
- Triggers `jump_girsanov_guard` (`ValueError`) on `alpha < 2` / `has_jumps=True` and demonstrates finite `jax.grad` of `ecf_flom_loss` at `alpha=1.3` with smoothed FLOM $(x^2+\varepsilon^2)^{p/2}$.
- Compares `NeuralSDE`, `LevyNeuralSDE`, and `CaputoFNODE` quantitatively while noting that marginal terminal ECF cannot identify temporal memory alone.

## Score 2 (Proficient, Minor Omissions)
- All checks pass, but explanations omit either the derivative blowup of $|x|^p$ at $x=0$ or the multi-time marginal caveat.

## Score 1 (Developing)
- Uses uncoupled paths for strong order, MSE loss on $\alpha<2$ jumps, or `dt**0.5` scaling in `LevyNeuralSDE`.

## Score 0 (Insufficient)
- Attempts Brownian Girsanov KL on jump processes or fails `test_m08.py`.
