"""Typed PRNG hygiene, float64 policy guard, and runtime metadata capture."""

from __future__ import annotations

import platform
import sys
from typing import Any

import jax
import jax.random as jr


def enable_x64() -> None:
    """Enable 64-bit floating-point precision in JAX (required by ADR-0003)."""
    jax.config.update("jax_enable_x64", True)


def make_key(seed: int) -> jax.Array:
    """Return a modern typed PRNG key (JEP 9263; avoids legacy PRNGKey)."""
    return jr.key(seed)


def split_keys(key: jax.Array, num: int = 2) -> jax.Array:
    """Split a typed PRNG key into ``num`` independent subkeys."""
    if num < 1:
        raise ValueError(f"num must be >= 1, got {num}")
    return jr.split(key, num)


def fold_key(key: jax.Array, tag: int) -> jax.Array:
    """Deterministically derive a child key labeled by integer ``tag``."""
    return jr.fold_in(key, tag)


def capture_runtime_metadata() -> dict[str, Any]:
    """Record reproducible environment, precision, and device metadata."""
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "jax_version": jax.__version__,
        "default_backend": jax.default_backend(),
        "x64_enabled": bool(jax.config.jax_enable_x64),
        "devices": [str(d) for d in jax.devices()],
    }
