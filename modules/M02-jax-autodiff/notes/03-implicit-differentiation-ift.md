# 3. Implicit Differentiation (IFT) & `@jax.custom_vjp`

Unrolling $K$ iterations of a fixed-point loop $z_{k+1} = F(z_k, \theta)$ stores all $K$ intermediate activations ($O(K)$ memory) and cannot differentiate through `jax.lax.while_loop`.

By the **Implicit Function Theorem**, at $z^* = F(z^*, \theta)$:
$$(I - J_z) \frac{\partial z^*}{\partial \theta} = J_\theta \implies \left(\frac{\partial \mathcal{L}}{\partial \theta}\right)^\top = v^\top J_\theta, \qquad \text{where } (I - J_z^\top) v = g = \frac{\partial \mathcal{L}}{\partial z^*}.$$
Using `@jax.custom_vjp`, we run `lax.while_loop` in **$O(1)$ memory** forward, save only `(z_star, theta, W, x)`, and solve $v = g + J_z^\top v$ matrix-free via `jax.vjp` in the backward pass (Blondel et al., 2022). Wrapping it inside `equinox.Module` makes it cleanly composable with `eqx.filter_jit` and `eqx.filter_grad`.
