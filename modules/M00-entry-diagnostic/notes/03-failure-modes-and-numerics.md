# 03 — Four Silent Numerical & Statistical Calibration Traps

All four traps below return **finite, plausible-looking output with zero Python exceptions**—which is why `M0` trains learners to catch them mechanically from day one.

| Trap | Minimal Trigger | Silent Failure | Exact Remedy |
| :--- | :--- | :--- | :--- |
| **1. Outer-Broadcast Explosion** | `a[:, None] - b` when `a, b` have shape `(N,)` (or subtracting `(N,)` from `(N, 1)`) | Silently allocates `(N, N)` matrix and broadcasts instead of elementwise difference | Explicitly validate `ndim` and matching axes (`pairwise_squared_distances` in `src/dpp_core/diagnostic.py`) |
| **2. Condition-Number Squaring** | Solving ill-conditioned least squares via `np.linalg.solve(A.T @ A, A.T @ b)` | $\kappa_2(A^T A) = \kappa_2(A)^2$ wipes out all 16 `float64` digits at $\kappa_2(A) \sim 10^8$ (Vandermonde, polynomial/spectral fits) | Solve directly via QR or SVD (`np.linalg.lstsq(A, b, rcond=None)`) |
| **3. Finite-Difference Cancellation V-Curve** | Forward difference $(f(x+h)-f(x))/h$ as $h \to 0$ | Truncation error $O(h)$ falls, then **round-off error $O(\epsilon_{\text{mach}}/h)$ climbs** — error floor stalls at $\sim 10^{-4}$ (`float32`) or $\sim 10^{-8}$ (`float64`) | Use `float64` + **complex-step** $\operatorname{Im} f(x + ih)/h$ (Squire & Trapp, 1998) for real-analytic checks, or exact AD (`M2`) |
| **4. Cauchy Sample Mean (LLN Failure)** | Averaging $N = 10^5$ Cauchy samples and reporting $\bar{X}_N$ | $\bar{X}_N \stackrel{d}{=} \text{Cauchy}(0, 1)$ never concentrates; adding data yields zero variance reduction | Check moment existence ($p < \alpha$) before averaging; use **median/quantiles** or characteristic-function / FLOM summaries (`M1`, `M5`, `M9`) |

## Why `float64` Policy Starts Here (ADR-0003)

In `simulations/calibration_traps.py`, watch the forward-difference V-curve side-by-side:
- In **`float32`** ($\epsilon_{\text{mach}} \approx 1.2 \times 10^{-7}$), the *best achievable* derivative accuracy stalls near **$10^{-4}$** — too noisy to distinguish a buggy adjoint from a true Jacobian!
- In **`float64`** ($\epsilon_{\text{mach}} \approx 2.2 \times 10^{-16}$), finite differences hit **$10^{-8}$**, and complex-step hits full machine precision **$\sim 10^{-16}$**.
