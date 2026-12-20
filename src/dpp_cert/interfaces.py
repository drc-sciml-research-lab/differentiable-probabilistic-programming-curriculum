"""Abstract interfaces isolating certificate issuance from storage, signing, and rendering."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LearnerProfile:
    """Minimal learner identity record (Phase 1 local / Phase 2+ OIDC subject)."""

    learner_id: str
    display_name: str
    email: str | None = None


@dataclass(frozen=True)
class ModuleCompletion:
    """Evidence that a single curriculum module mastery gate was passed."""

    module_id: str
    mcq_score: float | None = None
    rubric_score: float | None = None
    tests_passed: bool = False
    artifact_sha256: str | None = None
    completed_at: str | None = None


@dataclass(frozen=True)
class GateEvaluationResult:
    """Outcome of evaluating completion evidence against a DAG certificate tier."""

    tier_id: str
    tier_title: str
    eligible: bool
    passed_modules: tuple[str, ...]
    missing_modules: tuple[str, ...]
    missing_capstone_options: tuple[str, ...]
    earned_endorsements: tuple[str, ...]
    missing_extra_requirements: tuple[str, ...]
    reasons: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class SignedCredentialArtifact:
    """Issued credential payload paired with its integrity manifest metadata."""

    credential_id: str
    credential: dict[str, Any]
    manifest: dict[str, Any]
    credential_sha256: str
    verification_mode: str


class ProgressSource(ABC):
    """Source of learner profiles and passed module gate evidence."""

    @abstractmethod
    def get_learner_profile(self, learner_id: str) -> LearnerProfile:
        """Return learner profile metadata for ``learner_id``."""

    @abstractmethod
    def get_completed_modules(self, learner_id: str) -> dict[str, ModuleCompletion]:
        """Return mapping of ``module_id -> ModuleCompletion``."""

    @abstractmethod
    def get_extra_requirements(self, learner_id: str) -> set[str]:
        """Return satisfied extra requirement identifiers (e.g. blind recovery audit)."""


class CredentialSigner(ABC):
    """Integrity/signing boundary (Phase 1 SHA-256 manifest; Phase 2+ Ed25519 KMS)."""

    @abstractmethod
    def sign(self, credential_payload: dict[str, Any], *, dag_sha256: str) -> SignedCredentialArtifact:
        """Return a signed or digest-anchored credential artifact."""


class CertificateRenderer(ABC):
    """Human-readable certificate artifact renderer (Phase 1 ReportLab PDF)."""

    @abstractmethod
    def render(self, artifact: SignedCredentialArtifact, out_path: Path) -> Path:
        """Render ``artifact`` to ``out_path`` and return the written path."""
