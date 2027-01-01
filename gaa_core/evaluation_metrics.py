"""Exact Eq. (1)-(2) field scoring, complete-pair P/R/F1, signed error stats, and blind-test audit loader."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class AuditSummary:
    """Aggregated field-level and complete (P_fast, alpha) pair-level audit metrics."""

    n_papers: int
    n_matched_records: int
    n_extracted_pairs: int
    n_eval_fields: int
    n_correct: int
    n_wrong: int
    n_missing: int
    field_accuracy_pct: float
    non_missing_precision_pct: float
    missingness_pct: float
    pair_pass_5pct: int
    pair_precision_5pct: float
    pair_recall_5pct: float
    pair_f1_5pct: float
    pair_pass_10pct: int
    pair_precision_10pct: float
    pair_recall_10pct: float
    pair_f1_10pct: float


def check_numeric_tolerance(
    v_ext: Optional[float],
    v_ref: Optional[float],
    rel_tol: float = 0.05,
    abs_tol: float = 0.0,
) -> str:
    """Score a single numeric field under Eq. (1): |v_ext - v_ref| <= max(abs_tol, rel_tol * |v_ref|).

    Returns 'C' (correct), 'W' (wrong), or 'M' (missing).
    """
    if v_ref is None:
        raise ValueError("Reference value v_ref cannot be None when scoring a truth cell.")
    if v_ext is None:
        return "M"
    tol = max(abs_tol, rel_tol * abs(v_ref))
    return "C" if abs(v_ext - v_ref) <= tol else "W"


def compute_field_metrics(c: int, w: int, m: int) -> Dict[str, float]:
    """Compute Eq. (2) matched field accuracy C/(C+W+M), non-missing precision C/(C+W), and missingness."""
    total = c + w + m
    if total <= 0:
        raise ValueError("Total compared fields must be positive.")
    non_miss = c + w
    return {
        "field_accuracy_pct": 100.0 * c / total,
        "non_missing_precision_pct": (100.0 * c / non_miss) if non_miss > 0 else 0.0,
        "missingness_pct": 100.0 * m / total,
    }


def compute_pair_metrics(n_pass: int, n_extracted_pairs: int, n_matched_ref_pairs: int) -> Tuple[float, float, float]:
    """Compute complete (P_fast, alpha) pair precision, recall, and harmonic F1 (in percent)."""
    prec = 100.0 * n_pass / n_extracted_pairs if n_extracted_pairs > 0 else 0.0
    rec = 100.0 * n_pass / n_matched_ref_pairs if n_matched_ref_pairs > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def compute_signed_error_stats(signed_rel_errors_pct: Iterable[float]) -> Dict[str, float]:
    """Summarize signed relative errors (%) with median bias, IQR, P05/P95, and MdARE."""
    arr = np.asarray(list(signed_rel_errors_pct), dtype=float)
    if arr.size == 0:
        raise ValueError("Cannot compute error statistics on an empty sequence.")
    return {
        "n": int(arr.size),
        "median_signed_pct": float(np.median(arr)),
        "q25_pct": float(np.percentile(arr, 25)),
        "q75_pct": float(np.percentile(arr, 75)),
        "p05_pct": float(np.percentile(arr, 5)),
        "p95_pct": float(np.percentile(arr, 95)),
        "mdare_pct": float(np.median(np.abs(arr))),
        "within_5pct": float(100.0 * np.mean(np.abs(arr) <= 5.0)),
        "within_10pct": float(100.0 * np.mean(np.abs(arr) <= 10.0)),
    }


def evaluate_blind_test_csv(csv_path: str | Path) -> AuditSummary:
    """Load data/blind_test_15papers_item_audit.csv and recompute exact Eq. (1)-(2) and pair metrics."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    matched = [r for r in rows if r["row_status"] == "matched"]
    papers = {r["paper_id"] for r in rows}
    n_eval = sum(int(r["n_eval_fields"]) for r in matched)
    n_c = sum(int(r["n_correct"]) for r in matched)
    n_w = sum(int(r["n_wrong"]) for r in matched)
    n_m = sum(int(r["n_missing"]) for r in matched)
    if n_c + n_w + n_m != n_eval:
        raise ValueError(f"Field count mismatch: C+W+M={n_c + n_w + n_m} != n_eval={n_eval}")

    # Re-verify transport-pair tolerances directly from primary vs. extracted values
    n_ext_pairs = 0
    pass_5 = 0
    pass_10 = 0
    for r in matched:
        gt_pf = float(r["gt_p_fast"])
        gt_al = float(r["gt_alpha"])
        has_ext = bool(r["gaa_p_fast"].strip() and r["gaa_alpha"].strip())
        if has_ext:
            n_ext_pairs += 1
            ext_pf = float(r["gaa_p_fast"])
            ext_al = float(r["gaa_alpha"])
            ok5 = (
                check_numeric_tolerance(ext_pf, gt_pf, rel_tol=0.05) == "C"
                and check_numeric_tolerance(ext_al, gt_al, rel_tol=0.05) == "C"
            )
            ok10 = (
                check_numeric_tolerance(ext_pf, gt_pf, rel_tol=0.10) == "C"
                and check_numeric_tolerance(ext_al, gt_al, rel_tol=0.10) == "C"
            )
            pass_5 += int(ok5)
            pass_10 += int(ok10)

    fm = compute_field_metrics(n_c, n_w, n_m)
    p5, r5, f1_5 = compute_pair_metrics(pass_5, n_ext_pairs, len(matched))
    p10, r10, f1_10 = compute_pair_metrics(pass_10, n_ext_pairs, len(matched))

    return AuditSummary(
        n_papers=len(papers),
        n_matched_records=len(matched),
        n_extracted_pairs=n_ext_pairs,
        n_eval_fields=n_eval,
        n_correct=n_c,
        n_wrong=n_w,
        n_missing=n_m,
        field_accuracy_pct=fm["field_accuracy_pct"],
        non_missing_precision_pct=fm["non_missing_precision_pct"],
        missingness_pct=fm["missingness_pct"],
        pair_pass_5pct=pass_5,
        pair_precision_5pct=p5,
        pair_recall_5pct=r5,
        pair_f1_5pct=f1_5,
        pair_pass_10pct=pass_10,
        pair_precision_10pct=p10,
        pair_recall_10pct=r10,
        pair_f1_10pct=f1_10,
    )
