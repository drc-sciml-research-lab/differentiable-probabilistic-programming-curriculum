"""Build Open Badges 3.0 Final Release / W3C Verifiable Credential 2.0 JSON-LD payloads."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from dpp_cert.interfaces import GateEvaluationResult, LearnerProfile, ModuleCompletion

W3C_VC_V2_CONTEXT = "https://www.w3.org/ns/credentials/v2"
OB_V3_CONTEXT = "https://purl.imsglobal.org/spec/ob/v3p0/context-3.0.3.json"
DEFAULT_ISSUER_ID = "https://drc-sciml-research-lab.github.io/differentiable-probabilistic-programming-curriculum/"
DEFAULT_ISSUER_NAME = "DRC SciML Research Lab / Neuryte Learning Ltd"


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ISO-8601 (Python 3.10+ safe)."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def build_open_badge_credential(
    learner: LearnerProfile,
    evaluation: GateEvaluationResult,
    completions: dict[str, ModuleCompletion],
    *,
    dag_sha256: str,
    curriculum_id: str = "drc-dpp-sciml-v1",
    issuer_id: str = DEFAULT_ISSUER_ID,
    issuer_name: str = DEFAULT_ISSUER_NAME,
    credential_id: str | None = None,
    valid_from: str | None = None,
) -> dict[str, Any]:
    """Emit an Open Badges 3.0 / W3C VC v2.0 compatible JSON-LD dictionary.

    Raises:
        ValueError: If ``evaluation.eligible`` is False.
    """
    if not evaluation.eligible:
        raise ValueError(
            f"Cannot issue credential for tier '{evaluation.tier_id}': "
            f"{'; '.join(evaluation.reasons)}"
        )

    cid = credential_id or f"urn:uuid:{uuid.uuid4()}"
    issued = valid_from or utc_now_iso()

    endorsement_note = (
        f" Earned optional endorsements: {', '.join(evaluation.earned_endorsements)}."
        if evaluation.earned_endorsements
        else ""
    )
    criteria_narrative = (
        f"Satisfied all mastery gates for '{evaluation.tier_title}' ({evaluation.tier_id}) "
        f"under curriculum '{curriculum_id}' (dag.json SHA-256: {dag_sha256})."
        f"{endorsement_note}"
    )

    evidence: list[dict[str, Any]] = [
        {
            "id": f"urn:dpp:evidence:dag:{dag_sha256[:16]}",
            "type": ["Evidence"],
            "name": f"Curriculum DAG Manifest ({curriculum_id})",
            "description": f"Compiled curriculum/dag.json SHA-256: {dag_sha256}",
            "genre": "CurriculumManifest",
        }
    ]
    for mid in evaluation.passed_modules:
        rec = completions.get(mid)
        if rec is None:
            continue
        summary_parts = [f"tests_passed={rec.tests_passed}"]
        if rec.mcq_score is not None:
            summary_parts.append(f"mcq={rec.mcq_score:.3f}")
        if rec.rubric_score is not None:
            summary_parts.append(f"rubric={rec.rubric_score:.3f}")
        if rec.artifact_sha256:
            summary_parts.append(f"artifact_sha256={rec.artifact_sha256}")
        evidence.append(
            {
                "id": f"urn:dpp:evidence:module:{mid}",
                "type": ["Evidence"],
                "name": f"Module {mid} Mastery Gate",
                "narrative": "; ".join(summary_parts),
                "genre": "MasteryGateRecord",
            }
        )

    return {
        "@context": [W3C_VC_V2_CONTEXT, OB_V3_CONTEXT],
        "id": cid,
        "type": ["VerifiableCredential", "OpenBadgeCredential"],
        "name": evaluation.tier_title,
        "description": (
            f"Completion record for {evaluation.tier_title} "
            f"in Differentiable & Probabilistic Programming ({curriculum_id})."
        ),
        "issuer": {
            "id": issuer_id,
            "type": ["Profile"],
            "name": issuer_name,
            "url": issuer_id,
        },
        "validFrom": issued,
        "credentialSubject": {
            "id": f"urn:dpp:learner:{learner.learner_id}",
            "type": ["AchievementSubject"],
            "name": learner.display_name,
            "achievement": {
                "id": f"urn:dpp:achievement:{curriculum_id}:{evaluation.tier_id}",
                "type": ["Achievement"],
                "achievementType": "Certificate",
                "name": evaluation.tier_title,
                "description": (
                    f"Demonstrated mastery across required modules and gates "
                    f"for tier '{evaluation.tier_id}'."
                ),
                "criteria": {"narrative": criteria_narrative},
            },
        },
        "evidence": evidence,
    }
