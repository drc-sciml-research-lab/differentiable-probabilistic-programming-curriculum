# 03 — Initial Singularity & Stynes Graded-Mesh Caputo L1 Scheme

Even with smooth forcing $f(t)$, solutions of Caputo FDEs typically exhibit a weak initial singularity $u(t) \sim u_0 + c t^\beta$.
On a uniform grid ($r = 1$), the Caputo L1 scheme degrades from $O(N^{-(2-\beta)})$ to only $O(N^{-\beta})$.
Stynes, O'Riordan & Gracia (2017) prove that grading the mesh as $t_j = T(j/N)^r$ yields global max-norm convergence $O(N^{-\min(r\beta, 2-\beta)})$, so choosing $r = (2-\beta)/\beta$ restores optimal order $2 - \beta$.
