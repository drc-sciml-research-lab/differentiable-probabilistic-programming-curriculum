from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    """Return the repository root assuming this file lives under src/dpp_curriculum."""
    return Path(__file__).resolve().parents[2]
