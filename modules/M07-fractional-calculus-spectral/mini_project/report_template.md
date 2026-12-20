# M7 Report Template — Fractional Calculus & Spectral Methods

**Author:** *(Insert name)*  
**Commit / Precision / Hardware:** *(Insert git SHA, `JAX_ENABLE_X64=1`, CPU/GPU & XLA version)*

## 1. `operator_definitions_and_notation`
Define Riemann-Liouville integral, Caputo derivative, and Grünwald-Letnikov operator using $\beta \in (0, 1]$ (distinct from Lévy $\alpha$).

## 2. `mittag_leffler_and_fft_equivalence`
Report `float64` errors for $E_{1,1}(z)=e^z$, $E_{2,1}(z)=\cosh\sqrt{z}$, and `max |FFT - direct|` on the GL derivative.

## 3. `custom_vjp_reverse_correlation`
Derive and numerically verify the VJP pullback for both $y$ and $\beta$ against central finite differences, including the $-\log(\Delta t)\,\mathrm{out}$ term.

## 4. `stynes_graded_l1_singularity`
Embed log-log max-norm convergence curves for uniform ($r=1$) vs. optimal graded ($r=(2-\beta)/\beta$) meshes across $N \in \{32, 64, 128, 256\}$.

## 5. `limitations_and_negative_results`
Document Mittag-Leffler series cancellation for large negative $z$, over-grading ($r \gg (2-\beta)/\beta$) interior error degradation, and $O(N^2)$ cost of naive Caputo L1 history sums.
