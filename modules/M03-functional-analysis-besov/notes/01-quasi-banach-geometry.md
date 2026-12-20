# 1. Quasi-Banach Geometry ($0 < p < 1$)

## 1.1 Why Standard Functional Analysis Stops at $p = 1$

Classic Sobolev spaces $W^{s,p}$ and Besov spaces $B^s_{p,q}$ are introduced for $p \ge 1$ so unit balls remain convex and Hahn–Banach / duality theory holds. Yet in `M1` we proved that an $\alpha$-stable process with $\alpha \le 1$ has finite moments *only* for $0 < p < \alpha \le 1$. Thus sample-path regularity spaces for Lévy and LFSM dynamics naturally live in the **quasi-Banach** regime $0 < p < 1$.

## 1.2 The Quasi-Triangle Inequality

For any $0 < p < 1$ and $u, v \in \mathbb{R}$, concavity of $t \mapsto t^p$ yields subadditivity:
$$|u + v|^p \le |u|^p + |v|^p.$$
Conversely, convexity of $t \mapsto t^{1/p}$ on $[0, \infty)$ gives:
$$\|x + y\|_{\ell^p} = \left(\sum_k |x_k + y_k|^p\right)^{1/p} \le \left(\|x\|_{\ell^p}^p + \|y\|_{\ell^p}^p\right)^{1/p} \le 2^{1/p - 1}\bigl(\|x\|_{\ell^p} + \|y\|_{\ell^p}\bigr).$$
The constant $K_p = 2^{1/p - 1}$ is sharp (attained on disjoint unit vectors $e_1, e_2$ where $\|e_1 + e_2\|_{\ell^p} = 2^{1/p}$ while $\|e_1\|_{\ell^p} + \|e_2\|_{\ell^p} = 2$). For $p = 0.5$, $K_{0.5} = 2$, and the 2D unit ball $\{|x|^{0.5} + |y|^{0.5} \le 1\}$ pinches inward into a non-convex astroid!

## 1.3 Practical Consequence for Differentiable Regularity Norms

Because $\|x\|_{\ell^p}$ is non-convex for $p < 1$, gradient descent on naive $|d_{j,k}|^p$ hits a non-differentiable cusp at $0$ (infinite derivative for $p < 1$). Smoothing via $\sqrt{d_{j,k}^2 + \varepsilon}$ in `logsumexp` space yields finite, numerically stable AD gradients while preserving asymptotic scaling (see `M9`).
