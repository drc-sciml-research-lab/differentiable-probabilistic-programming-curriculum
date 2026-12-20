# M1 Mini-Project — Heavy-Tail CF Inversion & Moment-Boundary Audit

Build a reproducible `float64` audit comparing Gil-Pelaez midpoint quadrature, centered FFT inversion, and empirical moment / tail-index diagnostics across $\alpha \in \{0.8, 1.0, 1.5, 2.0\}$ and $\beta \in \{0.0, 0.7\}$.

## Deliverables
1. Verified pure-JAX `float64` implementation passing `DPP_GRADE_STARTER=1 pytest modules/M01-measure-lp-foundations/tests/test_m01.py`.
2. Short report following `report_template.md` covering precision comparisons (`float32` vs. `float64`), AD checks across $\alpha = 1$, and empirical $p$-th moment drift for $p < \alpha$ vs. $p \ge \alpha$.
