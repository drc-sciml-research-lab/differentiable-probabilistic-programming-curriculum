# 01 — Engine Architecture & Precision Policy

`FractionalLevyEngine` composes verified primitives from Track 2 (`M2` `DampedFixedPointSolver`, `M4` stiff ODE stability, `M7` `gl_fractional_deriv_fft` and Stynes graded `caputo_l1_solve`, `M8` `LevyNeuralSDE`, `ecf_flom_loss`, and `jump_girsanov_guard`) without importing JAX at `dpp_core.__init__` time (preserving `M00`'s pure Python/NumPy contract).
All numerical verification runs under `JAX_PLATFORMS=cpu JAX_ENABLE_X64=1` with typed `jax.random.key` PRNG splitting.
