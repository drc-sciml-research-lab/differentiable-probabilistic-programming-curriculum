# ADR-0004: Phase 1 MVP vs. Commercialisation-Readiness Boundary

- **Status:** Accepted
- **Date:** 2026-12-20
- **Deciders:** Davian Chin / DRC SciML Research Lab

## Context

This platform serves a dual horizon: (1) an immediate, local-first personal research mastery instrument, and (2) a clean modular foundation capable of evolving into a commercial, multi-tenant, institutional course platform without rewriting curriculum modules, assessments, or credential schemas. Over-building SaaS boilerplate now (auth, RBAC, Stripe, hosted sandboxes) wastes velocity before the golden exemplar (`M09`) proves pedagogical quality.

## Decision

### Build Now — Phase 1 MVP (Local-First / Single-Learner)
- Canonical DAG + strict validator + CI sync gate (`curriculum/dag.yaml`, `scripts/validate_dag.py`).
- Reusable pure-JAX core & verification utilities (`src/dpp_core/`) and module scaffolder (`scripts/scaffold_module.py`).
- Pure `pytest` + `hypothesis` + `chex` + deterministic SBC grading directly against `modules/Mxx/labs/starter/`.
- Isolated certificate engine (`src/dpp_cert/`) structured behind three narrow abstract interfaces (`interfaces.py`):
  1. **`ProgressSource`** → Phase 1: local JSON/pytest completion evidence.
  2. **`CredentialSigner`** → Phase 1: `LocalSha256ManifestSigner` emitting **Open Badges 3.0 Final Release (`context-3.0.3.json`) / W3C VC Data Model v2.0** JSON-LD (`validFrom`, `credentialSubject.achievement`, `evidence`) **without** a forged `DataIntegrityProof`, anchored by a canonical SHA-256 `manifest.json`.
  3. **`CertificateRenderer`** → Phase 1: `ReportLabCertificateRenderer` (ReportLab 4.x pure Python, BSD license, zero OS C libraries, built-in vector `QrCodeWidget`).
- **Dual Licensing from Day One:**
  - `LICENSE-CODE`: **Apache-2.0** covering `src/`, `scripts/`, `tests/`, `modules/*/labs/starter/`, `modules/*/simulations/`, `modules/*/tests/`, `Makefile`, CI workflows.
  - `LICENSE-CONTENT`: **CC BY-NC-SA 4.0** (with explicit commercial licensing clause) covering `docs/`, `adr/`, `modules/*/notes/`, `modules/*/assessments/`, `modules/*/mini_project/`, and `resources/curated/`.

### Defer via Clean Interfaces — Phase 2+ (Commercial / Multi-Tenant / Institutional)
| Deferred Capability | Plug-In Boundary / Standard |
| :--- | :--- |
| User auth, RBAC, multi-tenant orgs | OAuth2/OIDC + `ProgressSource` backed by Postgres (`tenant_id` scoping) |
| Payments & seat licensing | Stripe Checkout/Subscriptions outside the curriculum repo |
| Hosted untrusted execution & GPUs | **Modal Sandboxes** (GPU JAX) / **E2B Firecracker** (CPU microVMs) running the exact same `pytest` lab suites |
| Hidden grading & full solutions | Separate **All Rights Reserved** private companion repository (never committed here; referenced via `solution_location: "private-companion-repo"`) |
| Hosted cryptographic credential signing | Swap `CredentialSigner` to KMS/HSM-backed **Ed25519 `DataIntegrityProof` (`eddsa-rdfc-2022`)**, `did:web:...` controller, public verify URL, and revocation status list |
| Styled server-side PDF certificates | Keep ReportLab or swap `CertificateRenderer` to WeasyPrint inside controlled server Docker containers |
| Institutional LMS & analytics | **1EdTech LTI 1.3 Advantage** (AGS/NRPS/Deep Linking), **xAPI (IEEE 9274.1.1-2023)**, **Caliper 1.2**, optional Otter-Grader adapter |

## Consequences

- **Positive:** Zero SaaS maintenance burden in Phase 1; zero content/schema rewrites in Phase 2+; clean IP separation from commit one; honest local tamper-evidence with no fake cryptographic signatures.
- **Trade-off:** Phase 1 certificates prove self-attested local integrity (verifiable offline via `scripts/verify_certificate.py`), not third-party issuer authority. This limitation is stated explicitly on every rendered Phase 1 PDF and JSON manifest.
