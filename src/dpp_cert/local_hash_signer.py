"""Phase 1 local-first SHA-256 manifest signer (no forged cryptographic proof)."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from dpp_cert.interfaces import CredentialSigner, SignedCredentialArtifact
from dpp_cert.open_badge_builder import utc_now_iso


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize ``payload`` deterministically for hashing."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def compute_credential_sha256(payload: dict[str, Any]) -> str:
    """Return lowercase hex SHA-256 digest of canonicalized JSON payload."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


class LocalSha256ManifestSigner(CredentialSigner):
    """Anchor an Open Badges 3.0 payload via a local SHA-256 verification manifest.

    Phase 1 MVP intentionally omits ``proof`` (``DataIntegrityProof``) so local
    self-attestation is never misrepresented as a third-party Ed25519 signature.
    Phase 2+ swaps this class for a KMS-backed ``eddsa-rdfc-2022`` signer.
    """

    def sign(
        self,
        credential_payload: dict[str, Any],
        *,
        dag_sha256: str,
        signed_at: str | None = None,
    ) -> SignedCredentialArtifact:
        if "proof" in credential_payload:
            raise ValueError("LocalSha256ManifestSigner expects an unsigned payload without 'proof'.")
        digest = compute_credential_sha256(credential_payload)
        cid = str(credential_payload["id"])
        manifest = {
            "schema_version": "1.0.0",
            "verification_mode": "local_sha256_manifest",
            "credential_id": cid,
            "credential_sha256": digest,
            "dag_sha256": dag_sha256,
            "issued_at": signed_at or utc_now_iso(),
            "note": (
                "Phase 1 local-first self-attestation anchored by canonical JSON SHA-256. "
                "Does not carry a hosted Ed25519 DataIntegrityProof."
            ),
        }
        return SignedCredentialArtifact(
            credential_id=cid,
            credential=credential_payload,
            manifest=manifest,
            credential_sha256=digest,
            verification_mode="local_sha256_manifest",
        )
