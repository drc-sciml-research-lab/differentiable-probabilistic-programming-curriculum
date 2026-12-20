# 2. Global Convergence Orders

For a smooth ODE with exact solution $y(t_1)$, global error obeys $\|y_h(t_1) - y(t_1)\| = C h^p + O(h^{p+1})$, measured via OLS slope of $\log_2(\text{error})$ against $\log_2(h)$ in `float64`:
- **`Euler`:** order $p = 1$.
- **`Heun` (RK2):** order $p = 2$.
- **`Kvaerno3` (ESDIRK 3/2, L-stable):** order $p = 3$ (stiffly accurate).
