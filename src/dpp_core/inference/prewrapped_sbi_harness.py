"""Pre-wrapped SBI harness interface (Track 3 / M6 -> M11)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax


@dataclass(frozen=True)
class SbiHarnessConfig:
    """Configuration for the future ``sbijax``-backed inference harness."""

    num_simulations: int = 2000
    num_posterior_samples: int = 1000
    seed: int = 0
    method: str = "npe"


def run_prewrapped_sbi(
    prior_sampler: Callable[[jax.Array, int], jax.Array],
    simulator: Callable[[jax.Array, jax.Array], jax.Array],
    observation: jax.Array,
    config: SbiHarnessConfig = SbiHarnessConfig(),
) -> dict[str, Any]:
    """Stable Track 3 boundary referenced in ``curriculum/dag.yaml``.

    Full ``sbijax`` training and Modrák-style SBC diagnostics are implemented in M6.
    """
    raise NotImplementedError(
        "Pre-wrapped SBI harness interface stub (implemented when M6 lands; "
        f"requested method={config.method!r}, num_simulations={config.num_simulations})."
    )
