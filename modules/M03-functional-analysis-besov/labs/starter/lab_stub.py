"""Backward-faded starter lab for M3: Functional Analysis, Operators & Regularity Spaces."""

from __future__ import annotations

import jax


def dwt_periodic_decompose(
    x: jax.Array,
    *,
    wavelet: str = "db3",
    max_level: int = 5,
) -> tuple[jax.Array, list[jax.Array]]:
    """Periodized orthogonal 1D DWT via lax.conv_general_dilated conserving Parseval energy."""
    raise NotImplementedError("TODO(M3): circularly left-pad (L - 2) samples and apply VALID stride-2 conv.")


def besov_wavelet_norm(
    x: jax.Array,
    s: float | jax.Array,
    p: float | jax.Array,
    q: float | None = 2.0,
    *,
    wavelet: str = "db3",
    max_level: int = 6,
    eps: float = 1e-30,
) -> jax.Array:
    """Estimate empirical Besov B^s_{p,q}([0,1]) wavelet sequence (quasi-)norm."""
    raise NotImplementedError("TODO(M3): implement smooth logsumexp ell^p norm with 2^(m(s+0.5-1/p)) scaling.")


def estimate_besov_regularity_exponent(
    x: jax.Array,
    p: float | jax.Array,
    *,
    wavelet: str = "db3",
    min_level: int = 1,
    max_level: int = 6,
    eps: float = 1e-30,
) -> jax.Array:
    """Estimate critical Besov smoothness s*(p) via dyadic wavelet regression."""
    raise NotImplementedError("TODO(M3): regress log2((mean |d_m|^p)^(1/p)) against m and return -slope - 0.5.")


def gagliardo_seminorm(
    x: jax.Array,
    s: float | jax.Array,
    p: float | jax.Array,
    *,
    max_lag: int = 64,
    eps: float = 1e-30,
) -> jax.Array:
    """Compute smooth discrete periodic Gagliardo W^{s,p} seminorm."""
    raise NotImplementedError("TODO(M3): implement discrete double-integral ratio using jnp.roll and vmap.")
