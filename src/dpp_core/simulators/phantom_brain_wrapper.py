"""Pre-wrapped phantom-brain criticality simulator bridge (Track 3 / M10 -> M11)."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import jax.random as jr


@dataclass(frozen=True)
class PhantomBrainParams:
    """Parameters of the simplified branching/criticality toy simulator."""

    sigma: float = 0.98
    beta: float = 0.8
    alpha: float = 1.7
    drive_rate: float = 1.0
    subsampling_frac: float = 1.0


def simulate_branching_activity(
    key: jax.Array,
    n_steps: int,
    params: PhantomBrainParams = PhantomBrainParams(),
) -> jax.Array:
    """Placeholder Track 3 interface for M10/M11 regularity-diagnostics track learners.

    Full criticality-tunable ``(sigma, beta, alpha)`` phantom-brain dynamics land in M10.
    This minimal Poisson branching loop preserves the stable API contract referenced in
    ``curriculum/dag.yaml`` (``dpp_core.simulators.phantom_brain_wrapper``).
    """
    keys = jr.split(key, n_steps)

    def _step(carry: jax.Array, k: jax.Array) -> tuple[jax.Array, jax.Array]:
        k_prop, k_obs = jr.split(k, 2)
        lam = jnp.maximum(params.sigma * carry + params.drive_rate, 1e-6)
        dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
        nxt = jr.poisson(k_prop, lam).astype(dtype)
        obs = jr.binomial(k_obs, n=nxt.astype(jnp.int32), p=params.subsampling_frac).astype(dtype)
        return nxt, obs

    init = jnp.asarray(params.drive_rate, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
    _, activity = jax.lax.scan(_step, init, keys)
    return activity
