# Calibrated Rubric Exemplars — M7

## Score 3 (Exemplary)
- Strictly separates $\beta \in (0,1]$ from $\alpha \in (0,2]$ and validates $E_{1,1}(z) = e^z$ and $E_{2,1}(z) = \cosh(\sqrt{z})$ to `< 1e-13` in `float64`.
- Verifies zero-padded GL FFT matches direct $O(N^2)$ Toeplitz to `< 1e-12`, and checks `@jax.custom_vjp` against central finite differences for **both** $y$ and $\beta$ (including the $-\log(\Delta t)\,\mathrm{out}$ term).
- Reproduces Stynes et al. (2017) Caputo L1 max-norm slopes ($\approx \beta$ uniform vs. $\approx 2-\beta$ graded) across $N \in \{32, 64, 128, 256\}$.

## Score 2 (Proficient, Minor Omissions)
- Operators and graded L1 slopes pass, but VJP gradcheck omits $\beta$ or notes on large-negative Mittag-Leffler cancellation are brief.

## Score 1 (Developing)
- Uses unpadded circular FFT or forward-convolution adjoint, or fails to show uniform-vs-graded order separation.

## Score 0 (Insufficient)
- Conflates $\beta$ with $\alpha$, omits the memory tail of GL weights, or fails automated `test_m07.py` checks.
