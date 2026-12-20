"""Pure-Python tamper-evident certificate PDF renderer using ReportLab."""

from __future__ import annotations

from pathlib import Path

from reportlab.graphics.barcode.qr import QrCodeWidget
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from dpp_cert.interfaces import CertificateRenderer, SignedCredentialArtifact


class ReportLabCertificateRenderer(CertificateRenderer):
    """Render an A4 landscape PDF embedding credential ID, SHA-256 digests, and vector QR."""

    def render(self, artifact: SignedCredentialArtifact, out_path: Path) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cred = artifact.credential
        manifest = artifact.manifest
        subject = cred["credentialSubject"]
        achievement = subject["achievement"]
        issuer_name = cred["issuer"]["name"]
        learner_name = subject.get("name", subject.get("id", "Learner"))
        title = achievement["name"]
        valid_from = cred["validFrom"]
        dag_sha = manifest["dag_sha256"]
        cred_sha = artifact.credential_sha256
        cid = artifact.credential_id

        width, height = landscape(A4)
        c = canvas.Canvas(str(out_path), pagesize=(width, height))

        # Embed verifiable metadata directly inside the PDF document dictionary.
        c.setTitle(f"{title} — {learner_name}")
        c.setAuthor(issuer_name)
        c.setSubject(f"credential_id={cid}; credential_sha256={cred_sha}")
        c.setKeywords(f"OpenBadges3.0,W3C-VC-2.0,{cid},{cred_sha},{dag_sha}")

        # Outer border & subtle header bar
        margin = 14 * mm
        c.setStrokeColor(colors.HexColor("#1B365D"))
        c.setLineWidth(2.2)
        c.rect(margin, margin, width - 2 * margin, height - 2 * margin)
        c.setStrokeColor(colors.HexColor("#C59B27"))
        c.setLineWidth(0.9)
        c.rect(margin + 3.5 * mm, margin + 3.5 * mm, width - 2 * (margin + 3.5 * mm), height - 2 * (margin + 3.5 * mm))

        c.setFillColor(colors.HexColor("#1B365D"))
        c.setFont("Helvetica-Bold", 11)
        c.drawCentredString(width / 2, height - 34 * mm, issuer_name.upper())

        c.setFillColor(colors.HexColor("#4A5568"))
        c.setFont("Helvetica", 12)
        c.drawCentredString(width / 2, height - 45 * mm, "CERTIFICATE OF VERIFIED MASTERY (OPEN BADGES 3.0 FORMAT)")

        c.setFillColor(colors.HexColor("#0F172A"))
        c.setFont("Helvetica-Bold", 26)
        c.drawCentredString(width / 2, height - 66 * mm, learner_name)

        c.setStrokeColor(colors.HexColor("#C59B27"))
        c.setLineWidth(1.2)
        c.line(width / 2 - 70 * mm, height - 71 * mm, width / 2 + 70 * mm, height - 71 * mm)

        c.setFillColor(colors.HexColor("#334155"))
        c.setFont("Helvetica", 12)
        c.drawCentredString(width / 2, height - 82 * mm, "has satisfied all curriculum mastery gates and automated verifications for")

        c.setFillColor(colors.HexColor("#1B365D"))
        c.setFont("Helvetica-Bold", 19)
        c.drawCentredString(width / 2, height - 96 * mm, title)

        c.setFillColor(colors.HexColor("#475569"))
        c.setFont("Helvetica", 9.5)
        c.drawCentredString(
            width / 2,
            height - 107 * mm,
            "Differentiable & Probabilistic Programming for Fractional, Heavy-Tailed & Critical Dynamics",
        )

        # Cryptographic / integrity metadata block (bottom-left)
        left_x = margin + 12 * mm
        meta_y = 60 * mm
        c.setFillColor(colors.HexColor("#1E293B"))
        c.setFont("Helvetica-Bold", 8.5)
        c.drawString(left_x, meta_y + 8 * mm, "OFFLINE VERIFICATION RECORD")

        c.setFont("Courier", 7.8)
        c.setFillColor(colors.HexColor("#334155"))
        c.drawString(left_x, meta_y + 2 * mm, f"Credential ID : {cid}")
        c.drawString(left_x, meta_y - 4 * mm, f"validFrom UTC : {valid_from}")
        c.drawString(left_x, meta_y - 10 * mm, f"Payload SHA256: {cred_sha}")
        c.drawString(left_x, meta_y - 16 * mm, f"DAG SHA256    : {dag_sha}")
        c.drawString(left_x, meta_y - 22 * mm, f"Mode          : {artifact.verification_mode}")

        c.setFont("Helvetica-Oblique", 7.3)
        c.setFillColor(colors.HexColor("#64748B"))
        c.drawString(
            left_x,
            meta_y - 31 * mm,
            "Disclosure: Phase 1 local-first self-attestation (no third-party Ed25519 issuer signature). "
            "Verify offline via scripts/verify_certificate.py.",
        )

        # Crisp vector QR code (bottom-right)
        qr_payload = f"dpp-cert-v1:{cid}:{cred_sha[:16]}"
        qr = QrCodeWidget(qr_payload)
        qr.barLevel = "M"
        bounds = qr.getBounds()
        qr_size = 34 * mm
        w_qr = bounds[2] - bounds[0]
        h_qr = bounds[3] - bounds[1]
        drawing = Drawing(qr_size, qr_size, transform=[qr_size / w_qr, 0, 0, qr_size / h_qr, 0, 0])
        drawing.add(qr)
        drawing.drawOn(c, width - margin - qr_size - 12 * mm, margin + 12 * mm)

        c.setFont("Helvetica", 6.8)
        c.setFillColor(colors.HexColor("#475569"))
        c.drawCentredString(
            width - margin - qr_size / 2 - 12 * mm,
            margin + 8 * mm,
            "Offline ID + SHA256 prefix",
        )

        c.showPage()
        c.save()
        return out_path
