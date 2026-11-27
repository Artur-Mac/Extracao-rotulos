"""Multi-label masked evaluation metrics and inter-annotator agreement (Po, Kappa, Gwet AC1)."""

from __future__ import annotations

from typing import Any

import numpy as np

from vereda_evidence.schemas import ATTRIBUTE_KEYS


def compute_masked_multilabel_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    mask: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute per-attribute P/R/F1/support, macro-F1, and micro-F1 respecting mask m_ic."""
    y_true = np.asarray(y_true, dtype=np.int32)
    probs = np.asarray(probs, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    y_pred = (probs >= threshold).astype(np.int32)

    per_attr: dict[str, dict[str, float | int]] = {}
    f1s: list[float] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for j, attr in enumerate(ATTRIBUTE_KEYS):
        valid = mask[:, j]
        n_valid = int(valid.sum())
        if n_valid == 0:
            per_attr[attr] = {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "support_pos": 0,
                "support_eval": 0,
            }
            continue

        yt = y_true[valid, j]
        yp = y_pred[valid, j]
        tp = int(((yt == 1) & (yp == 1)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        support_pos = int((yt == 1).sum())

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        per_attr[attr] = {
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "support_pos": support_pos,
            "support_eval": n_valid,
        }
        f1s.append(f1)
        total_tp += tp
        total_fp += fp
        total_fn += fn

    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    micro_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (
        2 * micro_prec * micro_rec / (micro_prec + micro_rec)
        if (micro_prec + micro_rec) > 0
        else 0.0
    )

    return {
        "macro_f1": float(macro_f1),
        "micro_f1": float(micro_f1),
        "micro_precision": float(micro_prec),
        "micro_recall": float(micro_rec),
        "per_attribute": per_attr,
    }


def compute_binary_agreement(y_a: np.ndarray, y_b: np.ndarray) -> dict[str, float | int]:
    """Compute raw agreement Po, Cohen's Kappa, and Gwet's AC1 for two binary vectors."""
    a = np.asarray(y_a, dtype=np.int32).ravel()
    b = np.asarray(y_b, dtype=np.int32).ravel()
    n = len(a)
    if n == 0:
        return {"n": 0, "po": 0.0, "kappa": 0.0, "gwet_ac1": 0.0, "pos_a": 0, "pos_b": 0}

    po = float(np.mean(a == b))
    pa1 = float(np.mean(a == 1))
    pb1 = float(np.mean(b == 1))

    # Cohen's Kappa chance agreement
    pe_kappa = pa1 * pb1 + (1.0 - pa1) * (1.0 - pb1)
    if abs(1.0 - pe_kappa) < 1e-12:
        kappa = 1.0 if po >= 1.0 - 1e-12 else 0.0
    else:
        kappa = (po - pe_kappa) / (1.0 - pe_kappa)

    # Gwet's AC1 for binary ratings (q = 2)
    pi_1 = 0.5 * (pa1 + pb1)
    pe_ac1 = 2.0 * pi_1 * (1.0 - pi_1)
    if abs(1.0 - pe_ac1) < 1e-12:
        ac1 = 1.0 if po >= 1.0 - 1e-12 else 0.0
    else:
        ac1 = (po - pe_ac1) / (1.0 - pe_ac1)

    return {
        "n": int(n),
        "po": float(po),
        "kappa": float(kappa),
        "gwet_ac1": float(ac1),
        "pos_a": int((a == 1).sum()),
        "pos_b": int((b == 1).sum()),
        "prevalence": float(pi_1),
    }


def compute_multilabel_agreement_report(
    y_a: np.ndarray,
    y_b: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute Po, Cohen's Kappa, and Gwet's AC1 per attribute and macro-averaged."""
    per_attr: dict[str, dict[str, float | int]] = {}
    pos, kappas, ac1s = [], [], []
    for j, attr in enumerate(ATTRIBUTE_KEYS):
        if mask is not None:
            valid = np.asarray(mask[:, j], dtype=bool)
            va = y_a[valid, j]
            vb = y_b[valid, j]
        else:
            va = y_a[:, j]
            vb = y_b[:, j]
        stats = compute_binary_agreement(va, vb)
        per_attr[attr] = stats
        if stats["n"] > 0:
            pos.append(stats["po"])
            kappas.append(stats["kappa"])
            ac1s.append(stats["gwet_ac1"])

    return {
        "mean_po": float(np.mean(pos)) if pos else 0.0,
        "mean_kappa": float(np.mean(kappas)) if kappas else 0.0,
        "mean_gwet_ac1": float(np.mean(ac1s)) if ac1s else 0.0,
        "per_attribute": per_attr,
    }
