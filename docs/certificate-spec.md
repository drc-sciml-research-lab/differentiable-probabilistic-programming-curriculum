# Verifiable Certificate Specification (Open Badges 3.0 / W3C VC 2.0)

Implemented in **`src/dpp_cert/`** behind three swap-ready ABCs (`interfaces.py`) and verified offline by **`scripts/verify_certificate.py`**.

## 1. Standards Alignment

- **W3C Verifiable Credentials Data Model v2.0** (W3C Recommendation, May 15, 2025): `https://www.w3.org/ns/credentials/v2`
- **1EdTech Open Badges 3.0 Final Release** (May 29, 2024): `https://purl.imsglobal.org/spec/ob/v3p0/context-3.0.3.json`
- Strict schema: `curriculum/schemas/open_badge_v3.schema.json`

## 2. Phase 1 MVP Payload & Local SHA-256 Manifest

Phase 1 **never fabricates a cryptographic `DataIntegrityProof`**. Instead:

1. `gate_evaluator.py` evaluates learner completion evidence strictly against the compiled `curriculum/dag.json` (checking `required_modules`, `capstone_rule`, `optional_endorsements`, and `extra_requirements`).
2. `open_badge_builder.py` emits an OB 3.0 JSON-LD credential (`credential.json`) containing:
   - `@context`: ordered `["https://www.w3.org/ns/credentials/v2", "https://purl.imsglobal.org/spec/ob/v3p0/context-3.0.3.json"]`
   - `id`: `urn:uuid:<uuid4>`
   - `type`: `["VerifiableCredential", "OpenBadgeCredential"]`
   - `issuer`: `{id, type: ["Profile"], name, url}`
   - `validFrom`: UTC ISO-8601 timestamp (replaces legacy VC v1.1 `issuanceDate`)
   - `credentialSubject`: `{type: ["AchievementSubject"], id, achievement: {id, type: ["Achievement"], name, description, criteria: {narrative}}}`
   - `evidence`: array of `Evidence` records binding passed module IDs, test/rubric digests, and the `curriculum/dag.json` SHA-256 hash.
3. `local_hash_signer.py` computes the canonical JSON (`sort_keys=True, separators=(",", ":"), ensure_ascii=False`) SHA-256 digest and writes `manifest.json`:
   ```json
   {
     "verification_mode": "local_sha256_manifest",
     "credential_id": "urn:uuid:...",
     "credential_sha256": "<hex>",
     "dag_sha256": "<hex>",
     "issued_at": "2026-12-20T00:00:00Z",
     "note": "Phase 1 local-first self-attestation; no third-party cryptographic signature."
   }
   ```
4. `pdf_renderer.py` renders a landscape A4 certificate PDF using **ReportLab 4.x/5.x** (pure Python, BSD license, zero OS C libraries) containing:
   - Program & tier title, learner identifier, optional endorsements
   - Credential ID (`urn:uuid:...`), `validFrom` UTC timestamp, full `credential_sha256`, and `dag_sha256`
   - Crisp vector QR code (`reportlab.graphics.barcode.qr.QrCodeWidget`) encoding the offline verification payload (`dpp-cert-v1:<id>:<sha256[:16]>`)
   - PDF metadata (`Subject` & `Keywords`) duplicating `credential_id` and `credential_sha256` for programmatic tampering checks
   - Explicit disclosure banner marking Phase 1 local self-attestation status.

## 3. Offline Verification (`scripts/verify_certificate.py`)

`scripts/verify_certificate.py --verify <dir> --dag curriculum/dag.json` validates:
1. `credential.json` against `curriculum/schemas/open_badge_v3.schema.json`.
2. Recomputed canonical SHA-256 of `credential.json` equals `manifest.json["credential_sha256"]`.
3. SHA-256 of `curriculum/dag.json` equals `manifest.json["dag_sha256"]` (when `--dag` is supplied).
4. Optional PDF metadata check (`pypdf`) confirming `credential.pdf` carries the matching `credential_id` and `credential_sha256`.

## 4. Phase 2+ Hosted Cryptographic Upgrade Path

To upgrade to publicly verifiable institutional credentials **without editing any curriculum module or `open_badge_builder.py`**:
- Swap `LocalSha256ManifestSigner` for a KMS/HSM-backed **`Ed25519DataIntegritySigner`** emitting W3C `DataIntegrityProof` (`cryptosuite: "eddsa-rdfc-2022"`, `proofPurpose: "assertionMethod"`, `verificationMethod: "did:web:<domain>#key-1"`).
- Swap `ProgressSource` from local JSON evidence to a multi-tenant Postgres-backed graded submission store.
- Replace the QR payload with `https://verify.<domain>/c/<id>` and add `credentialStatus` revocation lists.
