# M7 Mini-Project — Fractional Operators & Graded-L1 Solver Report

Build and audit the pure-JAX `float64` fractional calculus operator suite (`src/dpp_core/fractional.py`):

1. Validate `mittag_leffler` against exact limits ($E_{1,1}(z)=e^z$, $E_{2,1}(z)=\cosh\sqrt{z}$) and document large-negative series cancellation.
2. Verify `gl_fractional_deriv_fft` matches `gl_fractional_deriv_direct` ($O(N^2)$) and benchmark reverse-correlation VJP gradients w.r.t. both `y` and `beta`.
3. Solve the singular Caputo IVP $u(t) = t^\beta + t^2$ with `caputo_l1_solve` on uniform ($r=1$) vs. Stynes graded ($r=(2-\beta)/\beta$) meshes.

Submit using `report_template.md` covering all five rubric sections.
