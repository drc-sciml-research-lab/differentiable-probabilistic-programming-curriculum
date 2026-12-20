"""Pure-NumPy diagnostic coding checks, MCQ scoring, and routing report builder for M0.

Intentionally has **zero JAX imports** so M0 runs cleanly on minimal Python + NumPy
environments matching ``curriculum/dag.yaml`` (``stack: ["python", "numpy"]``).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_STRAND_MAP: dict[str, str] = {
    "M0-LO1": "analysis",
    "M0-LO2": "linear_algebra",
    "M0-LO3": "probability",
    "M0-LO4": "python_numpy",
}

STRAND_TO_MODULE: dict[str, str] = {
    "analysis": "M1",
    "probability": "M1",
    "linear_algebra": "M2",
    "python_numpy": "M2",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _canonical_sha256(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(raw).hexdigest()


def pairwise_squared_distances(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute exact pairwise squared Euclidean distances ``||x_i - y_j||^2`` via broadcasting.

    Validates explicit 2D shapes ``(m, d)`` and ``(n, d)`` so 1D arrays cannot trigger
    silent outer-broadcast bugs. Returns shape ``(m, n)`` in ``float64``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.ndim != 2 or y_arr.ndim != 2:
        raise ValueError(
            f"Expected 2D arrays (m, d) and (n, d); got shapes {x_arr.shape} and {y_arr.shape}."
        )
    if x_arr.shape[1] != y_arr.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: x has d={x_arr.shape[1]}, y has d={y_arr.shape[1]}."
        )
    if x_arr.shape[0] == 0 or y_arr.shape[0] == 0:
        return np.empty((x_arr.shape[0], y_arr.shape[0]), dtype=np.float64)
    diff = x_arr[:, np.newaxis, :] - y_arr[np.newaxis, :, :]
    return np.sum(diff * diff, axis=-1)


def normalize_rows_logsumexp(logits: np.ndarray) -> np.ndarray:
    """Overflow/underflow-safe row-wise softmax computed in ``float64`` via max-shift."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D logits array (n_rows, n_cols); got shape {arr.shape}.")
    if arr.shape[1] == 0:
        raise ValueError("Cannot normalize rows with zero columns.")
    row_max = np.max(arr, axis=1, keepdims=True)
    shifted = arr - row_max
    log_z = row_max + np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    return np.exp(arr - log_z)


def symmetric_spectral_check(
    matrix: np.ndarray,
    *,
    sym_atol: float = 1e-10,
) -> dict[str, Any]:
    """Perform symmetric eigendecomposition (``np.linalg.eigh``) with numerical sanity diagnostics.

    Raises:
        ValueError: If ``matrix`` is not 2D, square, finite, or symmetric within ``sym_atol``.
    """
    a = np.asarray(matrix, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] == 0:
        raise ValueError(f"Expected non-empty square 2D matrix; got shape {a.shape}.")
    if not np.all(np.isfinite(a)):
        raise ValueError("Matrix must contain only finite values.")
    if not np.allclose(a, a.T, atol=sym_atol, rtol=0.0):
        max_asym = float(np.max(np.abs(a - a.T)))
        raise ValueError(f"Matrix is not symmetric within atol={sym_atol} (max |A - A^T|={max_asym:.3e}).")

    a_sym = 0.5 * (a + a.T)
    eigvals, eigvecs = np.linalg.eigh(a_sym)
    n = a_sym.shape[0]
    orth_err = float(np.linalg.norm(eigvecs.T @ eigvecs - np.eye(n, dtype=np.float64), ord="fro"))
    recon = (eigvecs * eigvals[np.newaxis, :]) @ eigvecs.T
    denom = max(float(np.linalg.norm(a_sym, ord="fro")), 1e-30)
    recon_rel_err = float(np.linalg.norm(recon - a_sym, ord="fro") / denom)

    abs_eigs = np.abs(eigvals)
    min_abs = float(np.min(abs_eigs))
    max_abs = float(np.max(abs_eigs))
    cond = float("inf") if min_abs == 0.0 else max_abs / min_abs

    return {
        "eigenvalues": eigvals,
        "eigenvectors": eigvecs,
        "orthogonality_error": orth_err,
        "reconstruction_rel_error": recon_rel_err,
        "condition_number": cond,
        "is_spd": bool(eigvals[0] > 0.0),
    }


def score_diagnostic_mcqs(
    mcqs_data: dict[str, Any],
    answers: dict[str, str],
    *,
    strand_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Score diagnostic MCQ responses and collect per-strand stats and misconceptions."""
    smap = DEFAULT_STRAND_MAP if strand_map is None else strand_map
    items = mcqs_data.get("items", [])
    if not items:
        raise ValueError("MCQ bank contains no items.")

    strand_totals: dict[str, int] = {}
    strand_correct: dict[str, int] = {}
    misconceptions: list[dict[str, str]] = []
    n_correct = 0

    for item in items:
        item_id = str(item["id"])
        obj_ref = str(item["objective_ref"])
        strand = smap.get(obj_ref, obj_ref)
        strand_totals[strand] = strand_totals.get(strand, 0) + 1
        strand_correct.setdefault(strand, 0)

        options = item["options"]
        chosen = answers.get(item_id)
        if chosen is None or chosen not in options:
            misconceptions.append(
                {
                    "item_id": item_id,
                    "objective_ref": obj_ref,
                    "strand": strand,
                    "chosen_option": "UNANSWERED" if chosen is None else str(chosen),
                    "misconception_id": f"{item_id}-UNANSWERED",
                    "feedback": "No valid option selected (expected one of A, B, C, D).",
                }
            )
            continue

        opt = options[chosen]
        if bool(opt["correct"]):
            n_correct += 1
            strand_correct[strand] += 1
        else:
            misconceptions.append(
                {
                    "item_id": item_id,
                    "objective_ref": obj_ref,
                    "strand": strand,
                    "chosen_option": chosen,
                    "misconception_id": str(opt["misconception_id"]),
                    "feedback": str(opt["feedback"]),
                }
            )

    strand_scores = {
        strand: round(strand_correct[strand] / strand_totals[strand], 6)
        for strand in sorted(strand_totals)
    }
    return {
        "n_total": len(items),
        "n_correct": n_correct,
        "mcq_score": round(n_correct / len(items), 6),
        "strand_scores": strand_scores,
        "triggered_misconceptions": misconceptions,
    }


def build_diagnostic_report(
    learner_id: str,
    mcq_summary: dict[str, Any],
    coding_checks: dict[str, bool],
    *,
    track_interest: str = "full_research",
    weekly_hours: int = 8,
    mcq_min_score: float = 0.75,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Build the canonical ``diagnostic_report.json`` routing artifact for M0."""
    required_checks = ("array_broadcasting", "eigendecomposition_sanity")
    missing = [c for c in required_checks if c not in coding_checks]
    if missing:
        raise ValueError(f"Missing required coding check results: {missing}")

    mcq_score = float(mcq_summary["mcq_score"])
    strand_scores: dict[str, float] = {k: float(v) for k, v in mcq_summary["strand_scores"].items()}
    passed_mcq = mcq_score >= mcq_min_score
    passed_coding = all(bool(coding_checks[c]) for c in required_checks)
    gate_passed = passed_mcq and passed_coding

    weak_strands = sorted(s for s, sc in strand_scores.items() if sc < mcq_min_score)
    remediation_targets = sorted({STRAND_TO_MODULE[s] for s in weak_strands if s in STRAND_TO_MODULE})
    all_high = gate_passed and bool(strand_scores) and all(sc >= 0.85 for sc in strand_scores.values())

    if all_high:
        recommended_entry = "M1+M2 (reading-bypass eligible)"
    elif remediation_targets == ["M1"]:
        recommended_entry = "M1"
    elif remediation_targets == ["M2"]:
        recommended_entry = "M2"
    else:
        recommended_entry = "M1+M2"

    body: dict[str, Any] = {
        "schema_version": "1.0.0",
        "module_id": "M0",
        "learner_id": learner_id,
        "generated_at": generated_at or _utc_now_iso(),
        "mcq_score": mcq_score,
        "mcq_min_score": mcq_min_score,
        "passed_mcq": passed_mcq,
        "coding_checks": {k: bool(v) for k, v in sorted(coding_checks.items())},
        "gate_passed": gate_passed,
        "strand_scores": strand_scores,
        "triggered_misconceptions": list(mcq_summary.get("triggered_misconceptions", [])),
        "routing": {
            "weak_strands": weak_strands,
            "remediation_targets": remediation_targets,
            "recommended_entry": recommended_entry,
            "reading_bypass_eligible": all_high,
            "bypass_note": (
                "Per curriculum/dag.yaml: M0 may waive selected reading blocks only; "
                "module mastery gates remain mandatory for certification unless formally challenged."
            ),
        },
        "srl_contract": {
            "track_interest": track_interest,
            "weekly_hours": int(weekly_hours),
            "review_schedule_days": [1, 5, 21, 60],
        },
    }
    body["report_sha256"] = _canonical_sha256(body)
    return body


def write_diagnostic_report(report: dict[str, Any], out_path: Path) -> Path:
    """Write ``report`` deterministically as UTF-8 JSON with trailing newline."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    out_path.write_text(text, encoding="utf-8", newline="\n")
    return out_path
