"""Stage 6: Error audit, Lavanderia sensitivity, Negation stress, LOO ERASER, PPI++, ONNX INT8, Figures, Tables, Pytest -> Gate G6."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

from vereda_evidence.calibration import evaluate_calibration, stable_sigmoid
from vereda_evidence.config import get_project_root, load_experiments, load_taxonomy
from vereda_evidence.discrepancy import ListingAuditService, compute_ppi_plus_plus
from vereda_evidence.export_onnx import export_and_benchmark_onnx
from vereda_evidence.metrics import compute_masked_multilabel_metrics
from vereda_evidence.models.transformer import MultiLabelMaskedTransformer
from vereda_evidence.rationale import LeaveOneOutRationaleExtractor
from vereda_evidence.schemas import ATTRIBUTE_KEYS
from vereda_evidence.storage import (
    extract_label_and_mask_arrays,
    extract_struct_array,
    save_reports_to_duckdb_and_parquet,
)
from vereda_evidence.weak_supervision import LexicalNegExMatcher

# Colorblind-safe Okabe-Ito palette
OKABE = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "black": "#1E293B",
    "grey": "#64748B",
}

ATTR_SHORT = {
    "elevador": "Elevador",
    "aceita_animais": "Aceita Pets",
    "vaga_garagem": "Vaga Garagem",
    "mobiliado": "Mobiliado",
    "portaria_acesso": "Portaria",
    "lavanderia": "Lavanderia",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def tex_escape(text: str) -> str:
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("$", "\\$")
        .replace("#", "\\#")
        .replace("_", "\\_")
        .replace("{", "\\{")
        .replace("}", "\\}")
    )


def compute_oof_calibration_curve(
    df_oof: pd.DataFrame,
    df_gold: pd.DataFrame,
    arm_id: str,
    fraction: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    sub = df_oof[
        (df_oof["arm_id"] == arm_id)
        & (np.isclose(df_oof["fraction"], fraction))
        & (df_oof["seed"] == seed)
    ].drop(columns=["fold"], errors="ignore").copy()
    merged = df_gold.merge(sub, on="listing_hash", how="inner")
    y_true, m_true = extract_label_and_mask_arrays(merged)
    logits = merged[[f"logit_{a}" for a in ATTRIBUTE_KEYS]].to_numpy(dtype=np.float64)
    taus = merged["tau"].to_numpy(dtype=np.float64)[:, None]
    probs_raw = stable_sigmoid(logits)
    probs_cal = stable_sigmoid(logits / taus)

    from vereda_evidence.calibration import compute_brier_score, compute_ece_and_bins

    ece_raw, bins_raw = compute_ece_and_bins(probs_raw, y_true, m_true, n_bins=10)
    ece_cal, bins_cal = compute_ece_and_bins(probs_cal, y_true, m_true, n_bins=10)
    return {
        "arm_id": arm_id,
        "ece_raw": ece_raw,
        "ece_cal": ece_cal,
        "brier_raw": compute_brier_score(probs_raw, y_true, m_true),
        "brier_cal": compute_brier_score(probs_cal, y_true, m_true),
        "bins_raw": bins_raw,
        "bins_cal": bins_cal,
        "merged": merged,
    }


def categorize_oof_errors(
    merged_winner: pd.DataFrame,
    tax_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Categorize FP and FN on winner's OOF predictions (negation, paraphrase/regional, vague, unanchored_struct)."""
    matcher = LexicalNegExMatcher(tax_cfg)
    y_true, m_true = extract_label_and_mask_arrays(merged_winner)
    probs = merged_winner[[f"prob_cal_{a}" for a in ATTRIBUTE_KEYS]].to_numpy(dtype=np.float64)
    preds = (probs >= 0.50).astype(int)

    fp_cats = {"negation_trap": 0, "ambiguous_trap": 0, "unanchored_lexical": 0, "other_fp": 0}
    fn_cats = {"paraphrase_or_regional": 0, "masked_lexical_missed": 0, "other_fn": 0}
    examples: list[dict[str, Any]] = []

    for i, row in merged_winner.iterrows():
        desc = str(row["description_clean"])
        outcomes = matcher.match_all(desc, "pt")
        for j, attr in enumerate(ATTRIBUTE_KEYS):
            if m_true[i, j] == 0:
                continue
            yt = int(y_true[i, j])
            yp = int(preds[i, j])
            if yt == yp:
                continue
            oc = outcomes[attr]
            if yp == 1 and yt == 0:
                if oc.negation_detected or oc.explicit_negative_hit:
                    cat = "negation_trap"
                elif oc.ambiguous_hit:
                    cat = "ambiguous_trap"
                elif oc.raw_affirmative_hit:
                    cat = "unanchored_lexical"
                else:
                    cat = "other_fp"
                fp_cats[cat] += 1
                if len(examples) < 15:
                    examples.append(
                        {
                            "type": "FP",
                            "category": cat,
                            "attribute": attr,
                            "prob_cal": round(float(probs[i, j]), 3),
                            "neighborhood": row.get("neighborhood"),
                            "snippet": desc[:260],
                        }
                    )
            elif yp == 0 and yt == 1:
                if not oc.affirmative_unnegated:
                    cat = "paraphrase_or_regional"
                else:
                    cat = "masked_lexical_missed"
                fn_cats[cat] += 1
                if len(examples) < 25:
                    examples.append(
                        {
                            "type": "FN",
                            "category": cat,
                            "attribute": attr,
                            "prob_cal": round(float(probs[i, j]), 3),
                            "neighborhood": row.get("neighborhood"),
                            "snippet": desc[:260],
                        }
                    )

    # Discrepancy in Gold Set itself (text ground truth vs portal struct flag)
    struct_vs_gold = {}
    for j, attr in enumerate(ATTRIBUTE_KEYS):
        col = f"struct_{attr}"
        if col not in merged_winner.columns:
            continue
        s_arr = merged_winner[col].astype(bool).to_numpy()
        valid = m_true[:, j] == 1
        y_arr = y_true[:, j] == 1
        text_only = int(np.sum(valid & y_arr & (~s_arr)))
        unanchored = int(np.sum(valid & (~y_arr) & s_arr))
        struct_vs_gold[attr] = {
            "text_only_in_gold": text_only,
            "unanchored_struct_in_gold": unanchored,
        }

    return {
        "total_fp": int(sum(fp_cats.values())),
        "total_fn": int(sum(fn_cats.values())),
        "fp_categories": fp_cats,
        "fn_categories": fn_cats,
        "gold_struct_discrepancy": struct_vs_gold,
        "sample_errors": examples,
    }


def compute_lavanderia_sensitivity(
    df_oof: pd.DataFrame,
    df_gold: pd.DataFrame,
    arms_to_check: list[tuple[str, float]],
) -> dict[str, Any]:
    """Pivot 5: Compare strict lavanderia vs (lavanderia U area_de_servico)."""
    out: dict[str, Any] = {}
    y_strict = df_gold["y_lavanderia"].to_numpy(dtype=np.int32)
    m_strict = df_gold["m_lavanderia"].to_numpy(dtype=np.int32)
    y_union = ((df_gold["y_lavanderia"] == 1) | (df_gold["area_de_servico"] == 1)).astype(np.int32).to_numpy()
    # In the union sensitivity view, area_de_servico rows are no longer ambiguous!
    m_union = np.where((df_gold["m_lavanderia"] == 1) | (df_gold["area_de_servico"] == 1), 1, 0)

    for arm_id, frac in arms_to_check:
        sub = df_oof[
            (df_oof["arm_id"] == arm_id)
            & (np.isclose(df_oof["fraction"], frac))
            & (df_oof["seed"] == 42)
        ]
        merged = df_gold[["listing_hash"]].merge(sub, on="listing_hash", how="inner")
        probs_lav = merged["prob_cal_lavanderia"].to_numpy(dtype=np.float64)
        preds = (probs_lav >= 0.50).astype(int)

        def _f1_bin(yt: np.ndarray, yp: np.ndarray, m: np.ndarray) -> dict[str, float | int]:
            v = m == 1
            tp = int(((yt[v] == 1) & (yp[v] == 1)).sum())
            fp = int(((yt[v] == 0) & (yp[v] == 1)).sum())
            fn = int(((yt[v] == 1) & (yp[v] == 0)).sum())
            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "support_pos": int((yt[v] == 1).sum())}

        out[f"{arm_id}@{frac:.2f}"] = {
            "strict_lavanderia": _f1_bin(y_strict, preds, m_strict),
            "union_lavanderia_plus_area_servico": _f1_bin(y_union, preds, m_union),
        }
    return out


def evaluate_negation_stress_suite(
    df_oof: pd.DataFrame,
    df_gold: pd.DataFrame,
    tax_cfg: dict[str, Any],
    arms: list[tuple[str, float]],
) -> dict[str, Any]:
    """Identify Gold listings containing negation or trap cues and compare models."""
    matcher = LexicalNegExMatcher(tax_cfg)
    stress_mask = np.zeros(len(df_gold), dtype=bool)
    for i, row in df_gold.iterrows():
        outcomes = matcher.match_all(str(row["description_clean"]), "pt")
        if any(outcomes[a].negation_detected or outcomes[a].ambiguous_hit for a in ATTRIBUTE_KEYS) or int(row["area_de_servico"]) == 1:
            stress_mask[i] = True

    df_stress = df_gold[stress_mask].reset_index(drop=True)
    y_st, m_st = extract_label_and_mask_arrays(df_stress)

    # Also build exact negation-pair mask for (listing, attr) where negation or trap occurs
    pair_mask = np.zeros_like(m_st)
    for i, row in df_stress.iterrows():
        outcomes = matcher.match_all(str(row["description_clean"]), "pt")
        for j, attr in enumerate(ATTRIBUTE_KEYS):
            if m_st[i, j] == 1 and (outcomes[attr].negation_detected or outcomes[attr].ambiguous_hit):
                pair_mask[i, j] = 1
        if int(row["area_de_servico"]) == 1 and m_st[i, ATTRIBUTE_KEYS.index("lavanderia")] == 1:
            pair_mask[i, ATTRIBUTE_KEYS.index("lavanderia")] = 1

    results: dict[str, Any] = {
        "n_stress_listings": int(len(df_stress)),
        "n_negated_or_trap_pairs": int(pair_mask.sum()),
        "models": {},
    }
    for arm_id, frac in arms:
        sub = df_oof[
            (df_oof["arm_id"] == arm_id)
            & (np.isclose(df_oof["fraction"], frac))
            & (df_oof["seed"] == 42)
        ]
        merged = df_stress[["listing_hash"]].merge(sub, on="listing_hash", how="inner")
        probs = merged[[f"prob_cal_{a}" for a in ATTRIBUTE_KEYS]].to_numpy(dtype=np.float64)
        overall_stress = compute_masked_multilabel_metrics(y_st, probs, m_st, threshold=0.50)

        # False positive rate specifically on negated/trap negative pairs (y=0 & pair_mask=1)
        trap_neg = (y_st == 0) & (pair_mask == 1)
        n_trap_neg = int(trap_neg.sum())
        fp_on_trap = int(((probs >= 0.50) & trap_neg).sum())
        trap_fpr = fp_on_trap / n_trap_neg if n_trap_neg > 0 else 0.0

        results["models"][f"{arm_id}@{frac:.2f}"] = {
            "stress_macro_f1": round(overall_stress["macro_f1"], 4),
            "stress_micro_f1": round(overall_stress["micro_f1"], 4),
            "trap_negative_pairs": n_trap_neg,
            "false_positives_on_traps": fp_on_trap,
            "trap_fpr": round(trap_fpr, 4),
        }
    return results


def compute_paired_bootstrap_significance(
    df_oof: pd.DataFrame,
    df_gold: pd.DataFrame,
    pairs: list[tuple[str, str, float, str, float]],
    n_boot: int = 10000,
    seed: int = 42,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Fast vectorized paired listing-level bootstrap test on macro-F1 differences."""
    y_true, m_true = extract_label_and_mask_arrays(df_gold)
    hashes = df_gold["listing_hash"].tolist()
    n_items = len(hashes)
    n_attrs = len(ATTRIBUTE_KEYS)

    def _get_tp_fp_fn_matrix(arm_id: str, frac: float) -> tuple[np.ndarray, float] | None:
        sub = df_oof[
            (df_oof["arm_id"] == arm_id) & (np.isclose(df_oof["fraction"], frac)) & (df_oof["seed"] == 42)
        ]
        if sub.empty:
            return None
        merged = df_gold[["listing_hash"]].merge(sub, on="listing_hash", how="inner")
        if len(merged) != n_items:
            return None
        probs = merged[[f"prob_cal_{a}" for a in ATTRIBUTE_KEYS]].to_numpy(dtype=np.float64)
        preds = (probs >= threshold).astype(np.int32)
        valid = m_true == 1
        tp = ((preds == 1) & (y_true == 1) & valid).astype(np.float64)
        fp = ((preds == 1) & (y_true == 0) & valid).astype(np.float64)
        fn = ((preds == 0) & (y_true == 1) & valid).astype(np.float64)
        stack = np.stack([tp, fp, fn], axis=-1)  # (N, 6, 3)
        f1_full = compute_masked_multilabel_metrics(y_true, probs, m_true, threshold=threshold)["macro_f1"]
        return stack, float(f1_full)

    rng = np.random.RandomState(seed)
    # Generate bootstrap indices in chunks to keep RAM tiny (<50 MB)
    comparisons: list[dict[str, Any]] = []
    cache: dict[tuple[str, float], tuple[np.ndarray, float] | None] = {}

    for label, arm_a, frac_a, arm_b, frac_b in pairs:
        if (arm_a, frac_a) not in cache:
            cache[(arm_a, frac_a)] = _get_tp_fp_fn_matrix(arm_a, frac_a)
        if (arm_b, frac_b) not in cache:
            cache[(arm_b, frac_b)] = _get_tp_fp_fn_matrix(arm_b, frac_b)
        ra = cache[(arm_a, frac_a)]
        rb = cache[(arm_b, frac_b)]
        if ra is None or rb is None:
            continue
        sa, f1_a = ra
        sb, f1_b = rb
        deltas = np.empty(n_boot, dtype=np.float64)
        chunk = 1000
        for start in range(0, n_boot, chunk):
            cur = min(chunk, n_boot - start)
            idx = rng.randint(0, n_items, size=(cur, n_items))
            sum_a = sa[idx].sum(axis=1)  # (cur, 6, 3)
            sum_b = sb[idx].sum(axis=1)
            denom_a = 2.0 * sum_a[:, :, 0] + sum_a[:, :, 1] + sum_a[:, :, 2]
            denom_b = 2.0 * sum_b[:, :, 0] + sum_b[:, :, 1] + sum_b[:, :, 2]
            f1s_a = np.where(denom_a > 0, (2.0 * sum_a[:, :, 0]) / np.maximum(denom_a, 1e-12), 0.0)
            f1s_b = np.where(denom_b > 0, (2.0 * sum_b[:, :, 0]) / np.maximum(denom_b, 1e-12), 0.0)
            deltas[start : start + cur] = f1s_a.mean(axis=1) - f1s_b.mean(axis=1)

        obs_delta = f1_a - f1_b
        p_le = float(np.mean(deltas <= 0.0))
        p_ge = float(np.mean(deltas >= 0.0))
        p_val = float(min(1.0, 2.0 * min(p_le, p_ge)))
        ci_lo, ci_hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
        comparisons.append(
            {
                "comparison": label,
                "arm_a": f"{arm_a}@{frac_a:.2f}",
                "arm_b": f"{arm_b}@{frac_b:.2f}",
                "macro_f1_a_oof": round(f1_a, 4),
                "macro_f1_b_oof": round(f1_b, 4),
                "delta_macro_f1": round(obs_delta, 4),
                "ci95_low": round(ci_lo, 4),
                "ci95_high": round(ci_hi, 4),
                "p_value_two_sided": round(p_val, 5),
                "significant_p005": bool(p_val < 0.05),
            }
        )
    return {"n_boot": n_boot, "n_listings": n_items, "comparisons": comparisons}


def compute_paraphrase_audit(
    df_oof: pd.DataFrame,
    df_gold: pd.DataFrame,
    tax_cfg: dict[str, Any],
    arms: list[tuple[str, float]],
) -> dict[str, Any]:
    """Measure model recall strictly on Gold positives missed by Lexical+NegEx rules (non-lexical paraphrases)."""
    matcher = LexicalNegExMatcher(tax_cfg)
    y_true, m_true = extract_label_and_mask_arrays(df_gold)
    nonlex_pairs: list[tuple[int, int, str, str, str]] = []
    for i, row in df_gold.iterrows():
        txt = str(row["description_clean"])
        out = matcher.match_all(txt, "pt")
        for j, attr in enumerate(ATTRIBUTE_KEYS):
            if m_true[i, j] == 1 and y_true[i, j] == 1 and (not out[attr].affirmative_unnegated):
                nonlex_pairs.append((i, j, str(row["listing_hash"])[:12], attr, txt[:220].replace("\n", " ")))

    models_out: dict[str, Any] = {}
    sample_cases: list[dict[str, Any]] = []
    for arm_id, frac in arms:
        sub = df_oof[
            (df_oof["arm_id"] == arm_id) & (np.isclose(df_oof["fraction"], frac)) & (df_oof["seed"] == 42)
        ]
        if sub.empty:
            continue
        merged = df_gold[["listing_hash"]].merge(sub, on="listing_hash", how="inner")
        probs = merged[[f"prob_cal_{a}" for a in ATTRIBUTE_KEYS]].to_numpy(dtype=np.float64)
        hits = [1 if probs[i, j] >= 0.50 else 0 for i, j, _, _, _ in nonlex_pairs]
        pvals = [float(probs[i, j]) for i, j, _, _, _ in nonlex_pairs]
        models_out[f"{arm_id}@{frac:.2f}"] = {
            "n_nonlexical_positives": len(nonlex_pairs),
            "recalled_count": int(sum(hits)),
            "paraphrase_recall": round(float(np.mean(hits)) if hits else 0.0, 4),
            "mean_prob_calibrated": round(float(np.mean(pvals)) if pvals else 0.0, 4),
        }
        if arm_id == arms[-1][0] and not sample_cases:
            for (i, j, h_short, attr, snip) in nonlex_pairs[:8]:
                sample_cases.append(
                    {
                        "listing_hash": h_short,
                        "attribute": attr,
                        "winner_prob": round(float(probs[i, j]), 3),
                        "recovered": bool(probs[i, j] >= 0.50),
                        "snippet": snip,
                    }
                )
    return {"n_nonlexical_positives": len(nonlex_pairs), "models": models_out, "examples": sample_cases}


def evaluate_hybrid_negex_guard(
    df_oof: pd.DataFrame,
    df_gold: pd.DataFrame,
    tax_cfg: dict[str, Any],
    winner_arm: str,
) -> dict[str, Any]:
    """Evaluate combining Winner calibrated probabilities with deterministic NegEx override on explicit negations."""
    matcher = LexicalNegExMatcher(tax_cfg)
    sub = df_oof[
        (df_oof["arm_id"] == winner_arm) & (np.isclose(df_oof["fraction"], 1.0)) & (df_oof["seed"] == 42)
    ]
    merged = df_gold.merge(sub.drop(columns=["fold"], errors="ignore"), on="listing_hash", how="inner")
    y_all, m_all = extract_label_and_mask_arrays(merged)
    probs_raw = merged[[f"prob_cal_{a}" for a in ATTRIBUTE_KEYS]].to_numpy(dtype=np.float64)
    probs_hybrid = probs_raw.copy()

    override_count = 0
    for i, row in merged.iterrows():
        out = matcher.match_all(str(row["description_clean"]), "pt")
        for j, attr in enumerate(ATTRIBUTE_KEYS):
            if out[attr].negation_detected and (not out[attr].affirmative_unnegated):
                if probs_hybrid[i, j] >= 0.50:
                    override_count += 1
                probs_hybrid[i, j] = min(probs_hybrid[i, j], 0.15)

    pure_metrics = compute_masked_multilabel_metrics(y_all, probs_raw, m_all, threshold=0.50)
    hyb_metrics = compute_masked_multilabel_metrics(y_all, probs_hybrid, m_all, threshold=0.50)

    # Stress-subset trap FPR comparison
    stress_mask = np.zeros(len(merged), dtype=bool)
    pair_mask = np.zeros_like(m_all)
    for i, row in merged.iterrows():
        out = matcher.match_all(str(row["description_clean"]), "pt")
        for j, attr in enumerate(ATTRIBUTE_KEYS):
            if m_all[i, j] == 1 and (out[attr].negation_detected or out[attr].ambiguous_hit):
                pair_mask[i, j] = 1
                stress_mask[i] = True
        if int(row["area_de_servico"]) == 1:
            stress_mask[i] = True
            if m_all[i, ATTRIBUTE_KEYS.index("lavanderia")] == 1:
                pair_mask[i, ATTRIBUTE_KEYS.index("lavanderia")] = 1

    trap_neg = (y_all == 0) & (pair_mask == 1)
    n_trap = int(trap_neg.sum())
    fp_pure_trap = int(((probs_raw >= 0.50) & trap_neg).sum())
    fp_hyb_trap = int(((probs_hybrid >= 0.50) & trap_neg).sum())

    return {
        "winner_arm": winner_arm,
        "overrides_flipped_count": override_count,
        "pure_neural_oof_macro_f1": round(pure_metrics["macro_f1"], 4),
        "hybrid_oof_macro_f1": round(hyb_metrics["macro_f1"], 4),
        "pure_neural_oof_micro_f1": round(pure_metrics["micro_f1"], 4),
        "hybrid_oof_micro_f1": round(hyb_metrics["micro_f1"], 4),
        "trap_negative_pairs": n_trap,
        "pure_neural_trap_fps": fp_pure_trap,
        "hybrid_trap_fps": fp_hyb_trap,
        "pure_neural_trap_fpr": round(fp_pure_trap / max(n_trap, 1), 4),
        "hybrid_trap_fpr": round(fp_hyb_trap / max(n_trap, 1), 4),
    }


def run_oof_loo_eraser(
    df_gold_folds: pd.DataFrame,
    winner_folds_dir: Path,
    max_len: int = 256,
    bs: int = 16,
) -> dict[str, Any]:
    """Compute strictly out-of-fold LOO rationales and ERASER Comprehensiveness / Sufficiency."""
    per_attr_comp: dict[str, list[float]] = {a: [] for a in ATTRIBUTE_KEYS}
    per_attr_suff: dict[str, list[float]] = {a: [] for a in ATTRIBUTE_KEYS}
    examples: list[dict[str, Any]] = []

    for k in sorted(df_gold_folds["fold"].unique()):
        fold_ckpt = winner_folds_dir / f"fold_{int(k)}"
        meta = json.loads((fold_ckpt / "vereda_model_meta.json").read_text(encoding="utf-8"))
        tau = float(meta.get("temperature_tau", 1.0))

        model = MultiLabelMaskedTransformer(
            model_name_or_ckpt=fold_ckpt,
            max_length=max_len,
            batch_size=bs,
            is_checkpoint=True,
        )
        model.load_for_inference()
        extractor = LeaveOneOutRationaleExtractor(
            lambda txts, m=model, t=tau: stable_sigmoid(m.predict_logits(txts) / t)
        )

        df_f = df_gold_folds[df_gold_folds["fold"] == k].reset_index(drop=True)
        for _, row in df_f.iterrows():
            desc = str(row["description_clean"])
            res_map = extractor.explain_listing(desc, decision_threshold=0.50)
            for attr in ATTRIBUTE_KEYS:
                rr = res_map[attr]
                if rr.prob_full >= 0.50 and rr.rationale_clause is not None:
                    per_attr_comp[attr].append(rr.comprehensiveness)
                    per_attr_suff[attr].append(rr.sufficiency)
                    if len(examples) < 12 and rr.comprehensiveness >= 0.15:
                        examples.append(
                            {
                                "fold": int(k),
                                "listing_hash": str(row["listing_hash"])[:12],
                                "neighborhood": row["neighborhood"],
                                "attribute": attr,
                                "prob_full": round(rr.prob_full, 3),
                                "rationale_clause": rr.rationale_clause,
                                "comprehensiveness": round(rr.comprehensiveness, 3),
                                "sufficiency": round(rr.sufficiency, 3),
                            }
                        )
        del model

    attr_summary = {}
    all_comp, all_suff = [], []
    for attr in ATTRIBUTE_KEYS:
        cs = per_attr_comp[attr]
        ss = per_attr_suff[attr]
        all_comp.extend(cs)
        all_suff.extend(ss)
        attr_summary[attr] = {
            "n_explained_positives": len(cs),
            "comprehensiveness_mean": round(float(np.mean(cs)), 4) if cs else 0.0,
            "sufficiency_mean": round(float(np.mean(ss)), 4) if ss else 0.0,
        }

    return {
        "overall_comprehensiveness": round(float(np.mean(all_comp)), 4) if all_comp else 0.0,
        "overall_sufficiency": round(float(np.mean(all_suff)), 4) if all_suff else 0.0,
        "n_explained_total": len(all_comp),
        "per_attribute": attr_summary,
        "qualitative_examples": examples,
    }


def run_pool_discrepancy_and_ppi(
    root: Path,
    df_gold: pd.DataFrame,
    df_oof: pd.DataFrame,
    df_pool: pd.DataFrame,
    winner_arm: str,
    winner_ckpt_dir: Path,
    exp_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Run calibrated Vereda ListingAuditService on Recife Unlabeled Pool + PPI++ unbiased estimates."""
    prod_meta = json.loads((winner_ckpt_dir / "vereda_model_meta.json").read_text(encoding="utf-8"))
    prod_tau = float(prod_meta.get("prod_tau", 1.0))
    audit_cfg = exp_cfg["audit"]

    prod_model = MultiLabelMaskedTransformer(
        model_name_or_ckpt=winner_ckpt_dir,
        max_length=int(exp_cfg["training"]["max_length"]),
        batch_size=int(exp_cfg["training"]["batch_size"]),
        is_checkpoint=True,
    )
    prod_model.load_for_inference()

    # Build LOO rationales on a sample or fast audit across full pool; enable LOO for sample + fast batch for all
    service = ListingAuditService(
        model_id=winner_arm,
        predict_logits_fn=prod_model.predict_logits,
        temperature_tau=prod_tau,
        decision_threshold=float(exp_cfg["training"]["decision_threshold"]),
        recovery_threshold=float(audit_cfg["text_only_recovery_threshold"]),
        unanchored_threshold=float(audit_cfg["unanchored_metadata_threshold"]),
        enable_loo_rationales=False,
    )

    struct_maps = []
    for _, row in df_pool.iterrows():
        struct_maps.append({a: bool(row[f"struct_{a}"]) for a in ATTRIBUTE_KEYS})

    reports = service.audit_batch(
        listing_hashes=df_pool["listing_hash"].tolist(),
        texts=df_pool["description_clean"].tolist(),
        struct_flags=struct_maps,
        area_de_servico_flags=[bool(x) for x in df_pool["area_de_servico"].tolist()],
    )
    del prod_model

    db_path, pq_path = save_reports_to_duckdb_and_parquet(
        reports,
        duckdb_path=root / "data" / "processed" / "vereda_audit.duckdb",
        parquet_path=root / "data" / "processed" / "vereda_audit_reports.parquet",
    )

    # Discrepancy counts across Unlabeled Pool
    pool_disc: dict[str, dict[str, float | int]] = {}
    pool_preds = np.zeros((len(reports), len(ATTRIBUTE_KEYS)), dtype=np.float64)
    pool_probs = np.zeros((len(reports), len(ATTRIBUTE_KEYS)), dtype=np.float64)
    for i, rep in enumerate(reports):
        for j, attr in enumerate(ATTRIBUTE_KEYS):
            ev = rep.attributes[attr]
            pool_preds[i, j] = 1.0 if ev.predicted_present else 0.0
            pool_probs[i, j] = ev.prob_calibrated

    # Gold OOF calibrated predictions for PPI++ calibration rectification!
    sub_oof = df_oof[
        (df_oof["arm_id"] == winner_arm) & (np.isclose(df_oof["fraction"], 1.0)) & (df_oof["seed"] == 42)
    ]
    merged_gold = df_gold.merge(sub_oof, on="listing_hash", how="inner")

    ppi_prevalence: dict[str, Any] = {}
    ppi_prevalence_unbiased: dict[str, Any] = {}
    ppi_recovery: dict[str, Any] = {}
    ppi_unanchored: dict[str, Any] = {}

    rec_thr = float(audit_cfg["text_only_recovery_threshold"])
    un_thr = float(audit_cfg["unanchored_metadata_threshold"])

    has_stratum = "sampling_stratum" in merged_gold.columns
    uniform_mask = (
        (merged_gold["sampling_stratum"] == "uniform_recife").to_numpy()
        if has_stratum
        else np.ones(len(merged_gold), dtype=bool)
    )

    for j, attr in enumerate(ATTRIBUTE_KEYS):
        types = [rep.attributes[attr].discrepancy_type for rep in reports]
        n_p = len(types)
        n_rec = sum(1 for t in types if t == "text_only_recovery")
        n_un = sum(1 for t in types if t == "unanchored_metadata")
        n_contra = sum(1 for t in types if t == "explicit_contradiction")
        n_ap = sum(1 for t in types if t == "aligned_positive")
        n_an = sum(1 for t in types if t == "aligned_negative")
        pool_disc[attr] = {
            "n_pool": n_p,
            "aligned_positive": n_ap,
            "aligned_negative": n_an,
            "text_only_recovery": n_rec,
            "unanchored_metadata": n_un,
            "explicit_contradiction": n_contra,
            "text_only_recovery_pct": round(100.0 * n_rec / n_p, 2),
            "unanchored_metadata_pct": round(100.0 * n_un / n_p, 2),
            "explicit_contradiction_pct": round(100.0 * n_contra / n_p, 2),
        }

        # PPI++ for true textual attribute prevalence on non-ambiguous Recife population
        valid_g = merged_gold[f"m_{attr}"].to_numpy() == 1
        y_g = merged_gold.loc[valid_g, f"y_{attr}"].to_numpy(dtype=np.float64)
        f_g = (merged_gold.loc[valid_g, f"prob_cal_{attr}"].to_numpy(dtype=np.float64) >= 0.50).astype(np.float64)
        f_u = pool_preds[:, j]
        ppi_prevalence[attr] = compute_ppi_plus_plus(y_g, f_g, f_u)

        valid_u = valid_g & uniform_mask
        y_gu = merged_gold.loc[valid_u, f"y_{attr}"].to_numpy(dtype=np.float64)
        f_gu = (merged_gold.loc[valid_u, f"prob_cal_{attr}"].to_numpy(dtype=np.float64) >= 0.50).astype(np.float64)
        ppi_prevalence_unbiased[attr] = compute_ppi_plus_plus(y_gu, f_gu, f_u)

        # PPI++ for text-only recovery rate: indicator {Y_text=1 AND struct=0}
        s_g = merged_gold.loc[valid_g, f"struct_{attr}"].astype(bool).to_numpy()
        p_g_cal = merged_gold.loc[valid_g, f"prob_cal_{attr}"].to_numpy(dtype=np.float64)
        y_rec_g = ((y_g == 1) & (~s_g)).astype(np.float64)
        f_rec_g = ((p_g_cal >= rec_thr) & (~s_g)).astype(np.float64)
        s_u = df_pool[f"struct_{attr}"].astype(bool).to_numpy()
        f_rec_u = ((pool_probs[:, j] >= rec_thr) & (~s_u)).astype(np.float64)
        ppi_recovery[attr] = compute_ppi_plus_plus(y_rec_g, f_rec_g, f_rec_u)

        # PPI++ for unanchored metadata rate: indicator {Y_text=0 AND struct=1}
        y_un_g = ((y_g == 0) & s_g).astype(np.float64)
        f_un_g = ((p_g_cal <= un_thr) & s_g).astype(np.float64)
        f_un_u = ((pool_probs[:, j] <= un_thr) & s_u).astype(np.float64)
        ppi_unanchored[attr] = compute_ppi_plus_plus(y_un_g, f_un_g, f_un_u)

    total_rec = sum(int(v["text_only_recovery"]) for v in pool_disc.values())
    total_un = sum(int(v["unanchored_metadata"]) for v in pool_disc.values())
    total_contra = sum(int(v["explicit_contradiction"]) for v in pool_disc.values())
    listings_with_contra = sum(
        1
        for rep in reports
        if any(rep.attributes[a].discrepancy_type == "explicit_contradiction" for a in ATTRIBUTE_KEYS)
    )
    listings_with_recovery = sum(
        1
        for rep in reports
        if any(rep.attributes[a].discrepancy_type == "text_only_recovery" for a in ATTRIBUTE_KEYS)
    )

    return {
        "n_pool": len(df_pool),
        "n_uniform_gold": int(uniform_mask.sum()),
        "duckdb_path": str(db_path),
        "parquet_path": str(pq_path),
        "production_tau": prod_tau,
        "pool_totals": {
            "total_attribute_cells": len(df_pool) * len(ATTRIBUTE_KEYS),
            "text_only_recovery_cells": total_rec,
            "unanchored_metadata_cells": total_un,
            "explicit_contradiction_cells": total_contra,
            "listings_with_any_recovery": listings_with_recovery,
            "listings_with_any_explicit_contradiction": listings_with_contra,
        },
        "pool_discrepancy_counts": pool_disc,
        "ppi_prevalence": ppi_prevalence,
        "ppi_prevalence_unbiased": ppi_prevalence_unbiased,
        "ppi_text_only_recovery": ppi_recovery,
        "ppi_unanchored_metadata": ppi_unanchored,
    }


def _short_arm_label(arm_id: str) -> str:
    """Concise human-readable label for a model arm ID."""
    if arm_id.startswith("E6b_"):
        parts = arm_id.split("_")
        # E6b_E5c_xlmr_kaggle_silver_asl_m10 -> E6b(E5c,m.10)
        base_tag = parts[1] if len(parts) > 1 else "E6b"
        m_tag = parts[-1] if parts[-1].startswith("m") else ""
        return f"E6b({base_tag},{m_tag})"
    return arm_id.split("_")[0]


def generate_figures(
    fig_dir: Path,
    master: dict[str, Any],
    cal_info: dict[str, Any],
    lav_sens: dict[str, Any],
    stress: dict[str, Any],
    disc_ppi: dict[str, Any],
    arch_256: dict[str, Any] | None = None,
    onnx_bench: dict[str, Any] | None = None,
    ctrl_ctx: dict[str, Any] | None = None,
) -> list[str]:
    """Generate 5 publication-grade figures (300 DPI PNG + vector PDF)."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    runs = master["runs"]
    winner_arm = master["winner_arm"]
    winner_key = master["winner_key"]
    max_len = int(master.get("max_length", 512))
    saved: list[str] = []

    def _save(fig: plt.Figure, stem: str) -> None:
        pdf_p = fig_dir / f"{stem}.pdf"
        png_p = fig_dir / f"{stem}.png"
        fig.savefig(pdf_p, bbox_inches="tight")
        fig.savefig(png_p, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.extend([str(pdf_p), str(png_p)])

    # ------------------------------------------------------------------
    # Fig 1: Dual-Track & Hexagonal Architecture Diagram
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 3.25))
    ax.set_xlim(0, 11.45)
    ax.set_ylim(0, 4.5)
    ax.axis("off")

    def _box(x: float, y: float, w: float, h: float, title: str, sub: str, fc: str, ec: str) -> None:
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.1,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.69, title, ha="center", va="center", fontsize=6.9, fontweight="bold", color=OKABE["black"])
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=5.7, color="#334155")

    _box(0.15, 3.05, 2.40, 1.15, "Trilha A: Kaggle EN", "49,3k -> 35,6k dedup\nAncoragem + Máscara m_ic", "#EFF6FF", OKABE["blue"])
    _box(0.15, 1.60, 2.40, 1.15, "Trilha B: ZAP PT-BR", "10 Bairros + LGPD\nSilver + Cleanlab + NegEx", "#ECFDF5", OKABE["green"])
    _box(0.15, 0.15, 2.40, 1.15, "Gold Set Auditado", "Dual-LLM GBNF -> N=200\n5-Fold Iter. Strat. + AC1", "#FFF7ED", OKABE["orange"])

    _box(3.10, 2.65, 2.65, 1.35, "Backbones Neurais", f"XLM-R (278M) | BERTimbau (109M)\nSDPA BF16 • max {max_len} tok • LoRA", "#F5F3FF", OKABE["purple"])
    _box(3.10, 0.50, 2.65, 1.45, "Perda, Sel. & Calibração", "Masked BCE vs. ASL • Sel. Val. Int.\nTemperature Scaling (tau) + NegEx", "#FEF2F2", OKABE["vermillion"])

    _box(6.30, 1.50, 2.45, 1.65, "Auditoria & Explicação", "Oclusão LOO (ERASER)\n3 Níveis Discrep. + Bootstrap\nEstimador PPI++ (IC 95%)", "#F0FDF4", OKABE["green"])
    onnx_lbl = f"ONNX FP32 ({onnx_bench['fp32_size_mb']:.0f} MB)" if onnx_bench else "ONNX FP32 (CPU)"
    _box(9.20, 1.50, 2.08, 1.65, "Inferência & Deploy", f"Contratos Pydantic v2\nDuckDB / Parquet\n{onnx_lbl}", "#F8FAFC", OKABE["black"])

    arrow_kw = dict(arrowstyle="->", lw=1.0, color="#475569", mutation_scale=10)
    for (x1, y1, x2, y2) in [
        (2.60, 3.62, 3.05, 3.45),
        (2.60, 2.17, 3.05, 3.15),
        (2.60, 0.72, 3.05, 1.15),
        (4.42, 2.60, 4.42, 2.00),
        (5.80, 3.25, 6.25, 2.55),
        (5.80, 1.25, 6.25, 2.05),
        (8.80, 2.32, 9.15, 2.32),
    ]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=arrow_kw)
    _save(fig, "fig1_architecture")

    # ------------------------------------------------------------------
    # Fig 2: Learning Curves (0%, 25%, 50%, 100%) + 25% Stability
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"width_ratios": [1.30, 1.08], "wspace": 0.28})
    curve_specs = [
        ("E0b_tfidf_logreg", "TF-IDF + Reg. Log. (E0b)", OKABE["grey"], "--", "o"),
        ("E1_xlmr_direct", "XLM-R Direto (E1)", OKABE["sky"], "-", "s"),
        ("E2_xlmr_kaggle_masked", "XLM-R + Kaggle EN (E2)", OKABE["blue"], "-", "^"),
        ("E4_bertimbau_direct", "BERTimbau Direto (E4)", OKABE["orange"], "-", "D"),
        ("E5a_bertimbau_zap_silver", "BERTimbau + Silver (E5a)", OKABE["green"], "-", "v"),
        ("E5b_xlmr_zap_silver", "XLM-R + Silver (E5b)", OKABE["purple"], "-.", "P"),
        ("E5c_xlmr_kaggle_silver", "XLM-R + Cascata (E5c)", OKABE["vermillion"], "-", "*"),
    ]
    for arm_id, lbl, col, ls, mk in curve_specs:
        xs, ys, sds = [], [], []
        for frac in (0.0, 0.25, 0.50, 1.00):
            key = f"{arm_id}@{frac:.2f}_s42"
            if key in runs:
                xs.append(frac * 100.0)
                ys.append(runs[key]["macro_f1_mean"])
                sds.append(runs[key]["macro_f1_sd"])
        if xs:
            ax1.errorbar(xs, ys, yerr=sds, label=lbl, color=col, linestyle=ls, marker=mk, markersize=4.5, capsize=2.3, linewidth=1.35)

    e0_neg = runs.get("E0a_lexical_negex_aware@1.00_s42", {}).get("macro_f1_mean")
    if e0_neg is not None:
        ax1.axhline(e0_neg, color=OKABE["black"], linestyle=":", linewidth=1.0, label=f"Lexical+NegEx ({e0_neg:.2f})")
    ax1.set_xlabel("Fração de Treino Local no Recife (%)")
    ax1.set_ylabel("F1 Macro (Média ± DP, 5 folds)")
    ax1.set_xticks([0, 25, 50, 100])
    ax1.set_ylim(0.0, 1.03)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=5.8)
    ax1.set_title("(a) Curvas de Aprendizagem (EN→PT vs. Cascata)")

    # Panel B: 25% low-resource regime comparison including 3-seed LoRA & E5c Cascade
    lora_25_all_folds = []
    for s in (42, 102, 202):
        k = f"E6a_xlmr_lora@0.25_s{s}"
        if k in runs:
            lora_25_all_folds.extend(runs[k]["fold_macro_f1s"])
    bar_items = [
        ("TF-IDF\n(E0b)", runs["E0b_tfidf_logreg@0.25_s42"]["macro_f1_mean"], runs["E0b_tfidf_logreg@0.25_s42"]["macro_f1_sd"], OKABE["grey"]),
        ("XLM-R\n(E1)", runs["E1_xlmr_direct@0.25_s42"]["macro_f1_mean"], runs["E1_xlmr_direct@0.25_s42"]["macro_f1_sd"], OKABE["sky"]),
        ("XLM+EN\n(E2)", runs["E2_xlmr_kaggle_masked@0.25_s42"]["macro_f1_mean"], runs["E2_xlmr_kaggle_masked@0.25_s42"]["macro_f1_sd"], OKABE["blue"]),
        ("LoRA 3s\n(E6a)", float(np.mean(lora_25_all_folds)), float(np.std(lora_25_all_folds, ddof=1)), OKABE["purple"]),
        ("BERT\n(E4)", runs["E4_bertimbau_direct@0.25_s42"]["macro_f1_mean"], runs["E4_bertimbau_direct@0.25_s42"]["macro_f1_sd"], OKABE["orange"]),
        ("B.+Sil\n(E5a)", runs["E5a_bertimbau_zap_silver@0.25_s42"]["macro_f1_mean"], runs["E5a_bertimbau_zap_silver@0.25_s42"]["macro_f1_sd"], OKABE["green"]),
    ]
    if "E5c_xlmr_kaggle_silver@0.25_s42" in runs:
        bar_items.append(
            ("Casc.\n(E5c)", runs["E5c_xlmr_kaggle_silver@0.25_s42"]["macro_f1_mean"], runs["E5c_xlmr_kaggle_silver@0.25_s42"]["macro_f1_sd"], OKABE["vermillion"])
        )
    bx = np.arange(len(bar_items))
    ax2.bar(bx, [x[1] for x in bar_items], yerr=[x[2] for x in bar_items], color=[x[3] for x in bar_items], capsize=2.8, alpha=0.9)
    ax2.set_xticks(bx)
    ax2.set_xticklabels([x[0] for x in bar_items], fontsize=5.5)
    ax2.set_ylabel("F1 Macro em 25% (~32 ex.)")
    ax2.set_ylim(0.0, 1.06)
    ax2.grid(axis="y", alpha=0.25)
    ax2.set_title("(b) Estabilidade em Poucos Dados (25%)")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.89, bottom=0.19, wspace=0.26)
    _save(fig, "fig2_learning_curves")

    # ------------------------------------------------------------------
    # Fig 3: Per-attribute F1 comparison at 100%
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    comp_arms = [
        ("E0a_lexical_negex_aware@1.00_s42", "Lexical+NegEx", OKABE["grey"]),
        ("E0b_tfidf_logreg@1.00_s42", "TF-IDF (E0b)", OKABE["sky"]),
        ("E2_xlmr_kaggle_masked@1.00_s42", "XLM-R+Kaggle (E2)", OKABE["blue"]),
        ("E5a_bertimbau_zap_silver@1.00_s42", "BERTimbau+Silver (E5a)", OKABE["green"]),
        ("E5c_xlmr_kaggle_silver@1.00_s42", "XLM-R+Cascata (E5c)", OKABE["orange"]),
        (winner_key, f"Vencedor ({_short_arm_label(winner_arm)})", OKABE["vermillion"]),
    ]
    seen_lbls = set()
    filtered_arms = []
    for k, lbl, col in comp_arms:
        if k not in seen_lbls and k in runs:
            seen_lbls.add(k)
            filtered_arms.append((k, lbl, col))

    x = np.arange(len(ATTRIBUTE_KEYS))
    w = 0.82 / len(filtered_arms)
    for idx_m, (k, lbl, col) in enumerate(filtered_arms):
        vals = [runs[k]["per_attribute"][a]["f1_mean"] for a in ATTRIBUTE_KEYS]
        sds = [runs[k]["per_attribute"][a]["f1_sd"] for a in ATTRIBUTE_KEYS]
        offset = (idx_m - (len(filtered_arms) - 1) / 2) * w
        ax.bar(x + offset, vals, width=w * 0.92, yerr=sds, capsize=1.5, label=lbl, color=col, alpha=0.92)

    ax.set_xticks(x)
    ax.set_xticklabels([ATTR_SHORT[a] for a in ATTRIBUTE_KEYS])
    ax.set_ylabel("F1 por Atributo (5 folds)")
    ax.set_ylim(0.0, 1.09)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=min(3, len(filtered_arms)), loc="upper center", bbox_to_anchor=(0.5, 1.21), frameon=False, fontsize=6.8)
    _save(fig, "fig3_per_attribute_f1")

    # ------------------------------------------------------------------
    # Fig 4: Calibration Reliability Diagram + Causal Ablations (Masking, 256 vs 512, ASL)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.1), gridspec_kw={"width_ratios": [1.0, 1.20], "wspace": 0.28})
    for bins, lbl, col, mk in [
        (cal_info["bins_raw"], f"Pré-Calibração (ECE OOF={cal_info['ece_raw']:.3f})", OKABE["vermillion"], "o"),
        (cal_info["bins_cal"], f"Temp. Scaling τ={cal_info['merged']['tau'].mean():.2f} (ECE OOF={cal_info['ece_cal']:.3f})", OKABE["blue"], "s"),
    ]:
        pts = [(b["avg_confidence"], b["empirical_accuracy"]) for b in bins if b["count"] > 0]
        if pts:
            ax1.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, linewidth=1.5, color=col, label=lbl)
    ax1.plot([0, 1], [0, 1], "--", color="#64748B", linewidth=1.0, label="Calibração Perfeita")
    ax1.set_xlabel("Confiança Média Predita")
    ax1.set_ylabel("Frequência Empírica Positiva")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", fontsize=6.2)
    ax1.set_title("(a) Diagrama de Confiabilidade (OOF)")

    # Panel B: Causal Ablations including controlled E5c 256 vs 512 when available
    best_bce = master.get("best_bce_backbone_for_e6b", "E2_xlmr_kaggle_masked")
    asl10_key = f"E6b_{best_bce}_asl_m10@1.00_s42"
    asl20_key = f"E6b_{best_bce}_asl_m20@1.00_s42"
    ab_entries: list[tuple[str, float, float, str]] = [
        ("E2 Mask\n0-sh", runs["E2_xlmr_kaggle_masked@0.00_s42"]["macro_f1_mean"], runs["E2_xlmr_kaggle_masked@0.00_s42"]["macro_f1_sd"], OKABE["blue"]),
        ("E3 Naïve\n0-sh", runs["E3_xlmr_kaggle_unmasked_an@0.00_s42"]["macro_f1_mean"], runs["E3_xlmr_kaggle_unmasked_an@0.00_s42"]["macro_f1_sd"], OKABE["vermillion"]),
        ("E2 Mask\n100%", runs["E2_xlmr_kaggle_masked@1.00_s42"]["macro_f1_mean"], runs["E2_xlmr_kaggle_masked@1.00_s42"]["macro_f1_sd"], OKABE["blue"]),
        ("E3 Naïve\n100%", runs["E3_xlmr_kaggle_unmasked_an@1.00_s42"]["macro_f1_mean"], runs["E3_xlmr_kaggle_unmasked_an@1.00_s42"]["macro_f1_sd"], OKABE["vermillion"]),
    ]
    if ctrl_ctx and "e5c_controlled_by_fraction" in ctrl_ctx:
        c100 = ctrl_ctx["e5c_controlled_by_fraction"]["1.00"]
        ab_entries.append(("E5c\n256 tok", float(c100["e5c_256_fold_macro_mean"]), float(c100["e5c_256_fold_macro_sd"]), OKABE["grey"]))
    elif arch_256 and "runs" in arch_256:
        r256 = arch_256["runs"].get(winner_key) or arch_256["runs"].get(arch_256["winner_key"])
        if r256:
            ab_entries.append(("Janela\n256 tok", r256["macro_f1_mean"], r256["macro_f1_sd"], OKABE["grey"]))
    ab_entries.append((f"E5c\n{max_len} tok", runs[winner_key]["macro_f1_mean"], runs[winner_key]["macro_f1_sd"], OKABE["green"]))
    if asl10_key in runs:
        ab_entries.append(("ASL\nm=.10", runs[asl10_key]["macro_f1_mean"], runs[asl10_key]["macro_f1_sd"], OKABE["orange"]))
    if asl20_key in runs:
        ab_entries.append(("ASL\nm=.20", runs[asl20_key]["macro_f1_mean"], runs[asl20_key]["macro_f1_sd"], OKABE["purple"]))

    bx4 = np.arange(len(ab_entries))
    ax2.bar(bx4, [e[1] for e in ab_entries], yerr=[e[2] for e in ab_entries], capsize=2.2, color=[e[3] for e in ab_entries], alpha=0.9)
    for idx_b, e in enumerate(ab_entries):
        ax2.text(idx_b, min(1.03, e[1] + e[2] + 0.022), f"{e[1]:.3f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold")
    ax2.set_xticks(bx4)
    ax2.set_xticklabels([e[0] for e in ab_entries], fontsize=5.5)
    ax2.set_ylabel("F1 Macro (5 folds)")
    ax2.set_ylim(0.0, 1.10)
    ax2.grid(axis="y", alpha=0.25)
    ax2.set_title("(b) Ablações: Máscara, 512 tok e ASL")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.89, bottom=0.19, wspace=0.26)
    _save(fig, "fig4_ablations_calibration")

    # ------------------------------------------------------------------
    # Fig 5: Recife Pool 3-Level Discrepancy Breakdown + PPI++ vs Classical 95% CIs
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"width_ratios": [1.08, 1.05], "wspace": 0.34})
    pool_disc = disc_ppi["pool_discrepancy_counts"]
    x = np.arange(len(ATTRIBUTE_KEYS))
    rec_pct = [pool_disc[a]["text_only_recovery_pct"] for a in ATTRIBUTE_KEYS]
    un_pct = [pool_disc[a]["unanchored_metadata_pct"] for a in ATTRIBUTE_KEYS]
    con_pct = [pool_disc[a].get("explicit_contradiction_pct", 0.0) for a in ATTRIBUTE_KEYS]
    w = 0.27
    ax1.bar(x - w, rec_pct, width=w, color=OKABE["green"], label="Recup. Texto (p≥0.8, s=0)")
    ax1.bar(x, un_pct, width=w, color=OKABE["sky"], label="Omissão Neutra (p≤0.2, s=1)")
    ax1.bar(x + w, con_pct, width=w, color=OKABE["vermillion"], label="Contrad. NegEx (neg ∧ s=1)")
    max_y = max(max(rec_pct + un_pct + con_pct, default=10.0) * 1.25, 18.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([ATTR_SHORT[a] for a in ATTRIBUTE_KEYS], rotation=20, ha="right")
    ax1.set_ylabel("Parcela do Pool Recife (%)")
    ax1.set_ylim(0.0, max_y)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=5.8, framealpha=0.92)
    ax1.set_title(f"(a) 3 Níveis de Discrepância (N={disc_ppi['n_pool']})")

    ppi_prev = disc_ppi.get("ppi_prevalence_exploratory_independent_f", disc_ppi.get("ppi_prevalence_unbiased", disc_ppi["ppi_prevalence"]))
    y_pos = np.arange(len(ATTRIBUTE_KEYS))
    c_means = [100.0 * ppi_prev[a]["theta_classical"] for a in ATTRIBUTE_KEYS]
    c_lo = [100.0 * (ppi_prev[a]["theta_classical"] - ppi_prev[a]["ci_classical_low"]) for a in ATTRIBUTE_KEYS]
    c_hi = [100.0 * (ppi_prev[a]["ci_classical_high"] - ppi_prev[a]["theta_classical"]) for a in ATTRIBUTE_KEYS]
    p_means = [100.0 * ppi_prev[a]["theta_ppi"] for a in ATTRIBUTE_KEYS]
    p_lo = [100.0 * (ppi_prev[a]["theta_ppi"] - ppi_prev[a]["ci_ppi_low"]) for a in ATTRIBUTE_KEYS]
    p_hi = [100.0 * (ppi_prev[a]["ci_ppi_high"] - ppi_prev[a]["theta_ppi"]) for a in ATTRIBUTE_KEYS]

    n_unif = disc_ppi.get("n_uniform_gold", 95)
    ax2.errorbar(c_means, y_pos + 0.14, xerr=[c_lo, c_hi], fmt="o", color=OKABE["grey"], capsize=2.5, markersize=4, label=f"Clássico (Gold unif. n={n_unif})")
    ax2.errorbar(p_means, y_pos - 0.14, xerr=[p_lo, p_hi], fmt="s", color=OKABE["blue"], capsize=2.5, markersize=4, label="PPI++ Exploratório (f_zs)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([ATTR_SHORT[a] for a in ATTRIBUTE_KEYS])
    ax2.set_xlabel("Prevalência Estimada (%, IC 95%)")
    ax2.set_xlim(0, 100)
    ax2.set_ylim(-0.6, 6.25)
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=6.0, framealpha=0.92)
    ax2.set_title("(b) PPI++ Exploratório vs. Clássico")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.89, bottom=0.22, wspace=0.35)
    _save(fig, "fig5_discrepancy_ppi")

    return saved


def generate_vereda_figures(
    fig_dir: Path,
    master: dict[str, Any],
    cal_info: dict[str, Any],
    disc_ppi: dict[str, Any],
    arch_256: dict[str, Any] | None = None,
    onnx_bench: dict[str, Any] | None = None,
    ctrl_ctx: dict[str, Any] | None = None,
) -> list[str]:
    """Generate 5 slide-native figures strictly following VEREDA Design System v3.1.0."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    runs = master["runs"]
    winner_arm = master["winner_arm"]
    winner_key = master["winner_key"]
    max_len = int(master.get("max_length", 512))
    saved: list[str] = []

    V = {
        "canvas": "#F6F4EF",
        "paper": "#FCFBF9",
        "subtle": "#ECEAE3",
        "ink": "#142D2D",
        "ink2": "#42504D",
        "muted": "#5A6663",
        "grid": "#E4DFD5",
        "solar": "#EA580C",
        "teal": "#0F6E65",
        "blue": "#1E507B",
        "amber": "#C97A16",
        "red": "#B33124",
    }

    rc_vereda = {
        "figure.facecolor": V["paper"],
        "axes.facecolor": V["paper"],
        "axes.edgecolor": V["grid"],
        "axes.labelcolor": V["ink"],
        "axes.titlecolor": V["ink"],
        "xtick.color": V["ink2"],
        "ytick.color": V["ink2"],
        "text.color": V["ink"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "legend.frameon": True,
        "legend.facecolor": V["paper"],
        "legend.edgecolor": V["grid"],
    }

    def _save_v(fig: plt.Figure, stem: str) -> None:
        png_p = fig_dir / f"{stem}.png"
        fig.savefig(png_p, dpi=280, bbox_inches="tight", facecolor=V["paper"])
        plt.close(fig)
        saved.append(str(png_p))

    with plt.rc_context(rc_vereda):
        # 1. Vereda Architecture Diagram (3px left accent bars, zero heavy fills)
        fig, ax = plt.subplots(figsize=(10.6, 4.1))
        fig.patch.set_facecolor(V["paper"])
        ax.set_facecolor(V["paper"])
        ax.set_xlim(0, 13.75)
        ax.set_ylim(0, 4.85)
        ax.axis("off")

        def _vcard(x: float, y: float, w: float, h: float, title: str, sub: str, accent: str) -> None:
            card = patches.FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.10",
                facecolor=V["paper"], edgecolor=V["grid"], linewidth=1.0,
            )
            ax.add_patch(card)
            bar = patches.Rectangle((x, y + 0.08), 0.10, h - 0.16, facecolor=accent, edgecolor="none")
            ax.add_patch(bar)
            ax.text(x + 0.24, y + h * 0.68, title, ha="left", va="center", fontsize=8.4, fontweight="bold", color=V["ink"])
            ax.text(x + 0.24, y + h * 0.29, sub, ha="left", va="center", fontsize=7.2, color=V["ink2"], linespacing=1.35)

        _vcard(0.20, 3.25, 2.95, 1.25, "Trilha A · Kaggle EN", "35.561 textos únicos\nAncoragem + Máscara m_ic", V["blue"])
        _vcard(0.20, 1.75, 2.95, 1.25, "Trilha B · ZAP PT-BR", "4.003 anúncios · 10 bairros\nSilver + Cleanlab + NegEx", V["teal"])
        _vcard(0.20, 0.25, 2.95, 1.25, "Gold Set · Recife", "N=200 · Dual-LLM → Juiz\n5-Fold Iter. Strat. (AC1=0,967)", V["amber"])

        _vcard(3.75, 2.75, 3.25, 1.65, f"Backbone ({max_len} tok)", "XLM-R Base (278M)\nBERTimbau (109M)\nSDPA BF16 • DynPad • LoRA", V["solar"])
        _vcard(3.75, 0.45, 3.25, 1.75, "Treino, Sel. & NegEx", "Masked BCE vs. ASL\nSeleção Val. Interna (zero vaz.)\nTemp. Scaling τ + NegEx Guard", V["red"])

        _vcard(7.60, 1.55, 2.75, 1.85, "Auditoria & PPI++", "LOO ERASER (Fidelidade)\n3 Níveis Discrepância\nBootstrap 10k + PPI++", V["teal"])
        onnx_sz = f"{onnx_bench['fp32_size_mb']:.0f} MB" if onnx_bench else "FP32"
        _vcard(10.90, 1.55, 2.60, 1.85, "Inferência ONNX CPU", f"ONNX FP32 ({onnx_sz}, CPU)\nEquivalência $3\\times 10^{{-6}}$\nINT8 barrado (Gate F6)", V["ink"])

        v_arr = dict(arrowstyle="-|>", lw=1.3, color=V["muted"], mutation_scale=11)
        for x1, y1, x2, y2 in [
            (3.22, 3.85, 3.68, 3.70),
            (3.22, 2.38, 3.68, 3.30),
            (3.22, 0.88, 3.68, 1.20),
            (5.37, 2.68, 5.37, 2.28),
            (7.08, 3.55, 7.52, 2.75),
            (7.08, 1.35, 7.52, 2.20),
            (10.42, 2.48, 10.83, 2.48),
        ]:
            ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=v_arr)
        _save_v(fig, "vereda_fig1_architecture")

        # 2. Vereda Learning Curves + 25% Regime
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8), gridspec_kw={"width_ratios": [1.3, 1.05], "wspace": 0.26})
        specs = [
            ("E0b_tfidf_logreg", "TF-IDF + Reg. Log.", V["muted"], "--", "o"),
            ("E1_xlmr_direct", "XLM-R Direto (E1)", V["blue"], "-", "s"),
            ("E2_xlmr_kaggle_masked", "XLM-R + Kaggle (E2)", V["teal"], "-", "^"),
            ("E4_bertimbau_direct", "BERTimbau Direto (E4)", V["amber"], "-", "D"),
            ("E5a_bertimbau_zap_silver", "BERTimbau + Silver (E5a)", V["ink"], "-", "v"),
            ("E5c_xlmr_kaggle_silver", "XLM-R + Cascata (E5c)", V["solar"], "-", "*"),
        ]
        for arm_id, lbl, col, ls, mk in specs:
            xs, ys, sds = [], [], []
            for frac in (0.0, 0.25, 0.50, 1.00):
                k = f"{arm_id}@{frac:.2f}_s42"
                if k in runs:
                    xs.append(frac * 100.0)
                    ys.append(runs[k]["macro_f1_mean"])
                    sds.append(runs[k]["macro_f1_sd"])
            if xs:
                ax1.errorbar(xs, ys, yerr=sds, label=lbl, color=col, linestyle=ls, marker=mk, markersize=5.5, capsize=2.8, linewidth=1.8)
        e0_neg = runs.get("E0a_lexical_negex_aware@1.00_s42", {}).get("macro_f1_mean")
        if e0_neg is not None:
            ax1.axhline(e0_neg, color=V["red"], linestyle=":", linewidth=1.4, label=f"Lexical + NegEx ({e0_neg:.2f})")
        ax1.set_xlabel("Fração de Anúncios Gold do Recife (%)")
        ax1.set_ylabel("F1 Macro OOF (5 folds)")
        ax1.set_xticks([0, 25, 50, 100])
        ax1.set_ylim(0.0, 1.04)
        ax1.grid(axis="y", color=V["grid"], alpha=0.8)
        ax1.legend(loc="lower right", fontsize=7.3)
        ax1.set_title("Curvas de Aprendizagem (EN→PT vs. Cascata)")

        lora_25 = [x for s in (42, 102, 202) if f"E6a_xlmr_lora@0.25_s{s}" in runs for x in runs[f"E6a_xlmr_lora@0.25_s{s}"]["fold_macro_f1s"]]
        bars = [
            ("TF-IDF", runs["E0b_tfidf_logreg@0.25_s42"]["macro_f1_mean"], runs["E0b_tfidf_logreg@0.25_s42"]["macro_f1_sd"], V["muted"]),
            ("XLM-R\n(E1)", runs["E1_xlmr_direct@0.25_s42"]["macro_f1_mean"], runs["E1_xlmr_direct@0.25_s42"]["macro_f1_sd"], V["blue"]),
            ("Kaggle\n(E2)", runs["E2_xlmr_kaggle_masked@0.25_s42"]["macro_f1_mean"], runs["E2_xlmr_kaggle_masked@0.25_s42"]["macro_f1_sd"], V["teal"]),
            ("LoRA 3s\n(E6a)", float(np.mean(lora_25)), float(np.std(lora_25, ddof=1)), V["amber"]),
            ("BERT\n(E4)", runs["E4_bertimbau_direct@0.25_s42"]["macro_f1_mean"], runs["E4_bertimbau_direct@0.25_s42"]["macro_f1_sd"], V["ink2"]),
            ("B.+Sil\n(E5a)", runs["E5a_bertimbau_zap_silver@0.25_s42"]["macro_f1_mean"], runs["E5a_bertimbau_zap_silver@0.25_s42"]["macro_f1_sd"], V["ink"]),
        ]
        if "E5c_xlmr_kaggle_silver@0.25_s42" in runs:
            bars.append(("Casc.\n(E5c)", runs["E5c_xlmr_kaggle_silver@0.25_s42"]["macro_f1_mean"], runs["E5c_xlmr_kaggle_silver@0.25_s42"]["macro_f1_sd"], V["solar"]))
        bx = np.arange(len(bars))
        ax2.bar(bx, [b[1] for b in bars], yerr=[b[2] for b in bars], color=[b[3] for b in bars], capsize=3, alpha=0.92)
        for idx_b, b in enumerate(bars):
            ax2.text(idx_b, min(1.03, b[1] + b[2] + 0.025), f"{b[1]:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax2.set_xticks(bx)
        ax2.set_xticklabels([b[0] for b in bars], fontsize=7.2)
        ax2.set_ylabel("F1 Macro em 25% (~32 ex.)")
        ax2.set_ylim(0.0, 1.09)
        ax2.grid(axis="y", color=V["grid"], alpha=0.8)
        ax2.set_title("Regime Escasso (25% Treino)")
        _save_v(fig, "vereda_fig2_learning_curves")

        # 3. Vereda Per-attribute F1
        fig, ax = plt.subplots(figsize=(9.2, 3.6))
        comp = [
            ("E0a_lexical_negex_aware@1.00_s42", "Lexical+NegEx", V["muted"]),
            ("E0b_tfidf_logreg@1.00_s42", "TF-IDF (E0b)", V["blue"]),
            ("E2_xlmr_kaggle_masked@1.00_s42", "XLM-R + Kaggle (E2)", V["teal"]),
            ("E5a_bertimbau_zap_silver@1.00_s42", "BERTimbau + Silver (E5a)", V["ink"]),
            (winner_key, f"Vencedor ({_short_arm_label(winner_arm)})", V["solar"]),
        ]
        seen = set()
        filt = []
        for k, l, c in comp:
            if k not in seen and k in runs:
                seen.add(k)
                filt.append((k, l, c))
        x = np.arange(len(ATTRIBUTE_KEYS))
        w = 0.80 / len(filt)
        for i_m, (k, l, c) in enumerate(filt):
            vals = [runs[k]["per_attribute"][a]["f1_mean"] for a in ATTRIBUTE_KEYS]
            sds = [runs[k]["per_attribute"][a]["f1_sd"] for a in ATTRIBUTE_KEYS]
            ax.bar(x + (i_m - (len(filt) - 1) / 2) * w, vals, width=w * 0.90, yerr=sds, capsize=1.8, label=l, color=c, alpha=0.92)
        ax.set_xticks(x)
        ax.set_xticklabels([ATTR_SHORT[a] for a in ATTRIBUTE_KEYS], fontsize=8.8)
        ax.set_ylabel("F1 por Atributo (5 folds)")
        ax.set_ylim(0.0, 1.12)
        ax.grid(axis="y", color=V["grid"], alpha=0.8)
        ax.legend(ncol=len(filt), loc="upper center", bbox_to_anchor=(0.5, 1.15), fontsize=7.8)
        _save_v(fig, "vereda_fig3_per_attribute_f1")

        # 4. Vereda Calibration + 256 vs 512 / Masking Ablation
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.7), gridspec_kw={"width_ratios": [1.0, 1.2], "wspace": 0.28})
        for bins, lbl, col, mk in [
            (cal_info["bins_raw"], f"Pré-Calibração (ECE OOF={cal_info['ece_raw']:.3f})", V["red"], "o"),
            (cal_info["bins_cal"], f"Temp. Scaling τ={cal_info['merged']['tau'].mean():.2f} (ECE OOF={cal_info['ece_cal']:.3f})", V["teal"], "s"),
        ]:
            pts = [(b["avg_confidence"], b["empirical_accuracy"]) for b in bins if b["count"] > 0]
            if pts:
                ax1.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, linewidth=1.8, color=col, label=lbl)
        ax1.plot([0, 1], [0, 1], "--", color=V["muted"], linewidth=1.1, label="Calibração Perfeita")
        ax1.set_xlabel("Confiança Predita")
        ax1.set_ylabel("Frequência Empírica Positiva")
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.grid(color=V["grid"], alpha=0.8)
        ax1.legend(loc="upper left", fontsize=7.5)
        ax1.set_title("Confiabilidade Probabilística (OOF)")

        best_bce = master.get("best_bce_backbone_for_e6b", "E2_xlmr_kaggle_masked")
        v_ab = [
            ("E2 Mask\n0-shot", runs["E2_xlmr_kaggle_masked@0.00_s42"]["macro_f1_mean"], V["teal"]),
            ("E3 Naïve\n0-shot", runs["E3_xlmr_kaggle_unmasked_an@0.00_s42"]["macro_f1_mean"], V["red"]),
        ]
        if ctrl_ctx and "e5c_controlled_by_fraction" in ctrl_ctx:
            v_ab.append(("E5c\n256 tok", float(ctrl_ctx["e5c_controlled_by_fraction"]["1.00"]["e5c_256_fold_macro_mean"]), V["muted"]))
        elif arch_256 and "runs" in arch_256:
            r256 = arch_256["runs"].get(winner_key) or arch_256["runs"].get(arch_256["winner_key"])
            if r256:
                v_ab.append(("Janela\n256 tok", r256["macro_f1_mean"], V["muted"]))
        v_ab.append((f"E5c\n{max_len} tok", runs[winner_key]["macro_f1_mean"], V["solar"]))
        asl10 = f"E6b_{best_bce}_asl_m10@1.00_s42"
        if asl10 in runs:
            v_ab.append(("ASL\nm=0.10", runs[asl10]["macro_f1_mean"], V["blue"]))
        bxv = np.arange(len(v_ab))
        ax2.bar(bxv, [e[1] for e in v_ab], color=[e[2] for e in v_ab], alpha=0.92, width=0.58)
        for i_b, e in enumerate(v_ab):
            ax2.text(i_b, e[1] + 0.025, f"{e[1]:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax2.set_xticks(bxv)
        ax2.set_xticklabels([e[0] for e in v_ab], fontsize=7.6)
        ax2.set_ylabel("F1 Macro (5 folds)")
        ax2.set_ylim(0.0, 1.08)
        ax2.grid(axis="y", color=V["grid"], alpha=0.8)
        ax2.set_title("Impacto da Máscara m_ic, Contexto 512 e ASL")
        _save_v(fig, "vereda_fig4_ablations_calibration")

        # 5. Vereda Pool 3-Level Discrepancy + PPI++
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"width_ratios": [1.08, 1.05], "wspace": 0.34})
        pool_disc = disc_ppi["pool_discrepancy_counts"]
        x = np.arange(len(ATTRIBUTE_KEYS))
        rec_p = [pool_disc[a]["text_only_recovery_pct"] for a in ATTRIBUTE_KEYS]
        un_p = [pool_disc[a]["unanchored_metadata_pct"] for a in ATTRIBUTE_KEYS]
        con_p = [pool_disc[a].get("explicit_contradiction_pct", 0.0) for a in ATTRIBUTE_KEYS]
        w = 0.27
        ax1.bar(x - w, rec_p, width=w, color=V["teal"], label="Recuperação Texto (p≥0.8, s=0)")
        ax1.bar(x, un_p, width=w, color=V["blue"], label="Omissão Neutra (p≤0.2, s=1)")
        ax1.bar(x + w, con_p, width=w, color=V["red"], label="Contradição NegEx (neg ∧ s=1)")
        ax1.set_xticks(x)
        ax1.set_xticklabels([ATTR_SHORT[a] for a in ATTRIBUTE_KEYS], rotation=18, ha="right", fontsize=8.0)
        ax1.set_ylabel("Parcela do Pool Recife (%)")
        ax1.set_ylim(0.0, max(max(rec_p + un_p + con_p, default=10.0) * 1.25, 18.0))
        ax1.grid(axis="y", color=V["grid"], alpha=0.8)
        ax1.legend(loc="upper right", fontsize=7.0)
        ax1.set_title(f"Auditoria de 3 Níveis no Pool (N={disc_ppi['n_pool']})")

        ppi_prev = disc_ppi.get("ppi_prevalence_exploratory_independent_f", disc_ppi.get("ppi_prevalence_unbiased", disc_ppi["ppi_prevalence"]))
        y_pos = np.arange(len(ATTRIBUTE_KEYS))
        c_m = [100.0 * ppi_prev[a]["theta_classical"] for a in ATTRIBUTE_KEYS]
        c_l = [100.0 * (ppi_prev[a]["theta_classical"] - ppi_prev[a]["ci_classical_low"]) for a in ATTRIBUTE_KEYS]
        c_h = [100.0 * (ppi_prev[a]["ci_classical_high"] - ppi_prev[a]["theta_classical"]) for a in ATTRIBUTE_KEYS]
        p_m = [100.0 * ppi_prev[a]["theta_ppi"] for a in ATTRIBUTE_KEYS]
        p_l = [100.0 * (ppi_prev[a]["theta_ppi"] - ppi_prev[a]["ci_ppi_low"]) for a in ATTRIBUTE_KEYS]
        p_h = [100.0 * (ppi_prev[a]["ci_ppi_high"] - ppi_prev[a]["theta_ppi"]) for a in ATTRIBUTE_KEYS]
        ax2.errorbar(c_m, y_pos + 0.14, xerr=[c_l, c_h], fmt="o", color=V["muted"], capsize=3.0, markersize=4.5, label=f"Clássico (n={disc_ppi.get('n_uniform_gold', 95)})")
        ax2.errorbar(p_m, y_pos - 0.14, xerr=[p_l, p_h], fmt="s", color=V["solar"], capsize=3.0, markersize=4.5, label="PPI++ Explor. (f_zs)")
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([ATTR_SHORT[a] for a in ATTRIBUTE_KEYS], fontsize=8.0)
        ax2.set_xlabel("Prevalência Estimada (%, IC 95%)")
        ax2.set_xlim(0, 100)
        ax2.set_ylim(-0.6, 6.25)
        ax2.grid(axis="x", color=V["grid"], alpha=0.8)
        ax2.legend(loc="upper right", fontsize=7.3)
        ax2.set_title("PPI++ Exploratório vs. Clássico")
        _save_v(fig, "vereda_fig5_discrepancy_ppi")

    return saved


def generate_latex_tables(
    tab_dir: Path,
    kaggle_sum: dict[str, Any],
    zap_sum: dict[str, Any],
    iaa: dict[str, Any],
    master: dict[str, Any],
    lav_sens: dict[str, Any],
    stress: dict[str, Any],
    loo: dict[str, Any],
    disc_ppi: dict[str, Any],
    onnx_bench: dict[str, Any],
    stage3_perf: dict[str, Any],
    sig_tests: dict[str, Any] | None = None,
    paraphrase_res: dict[str, Any] | None = None,
    hybrid_res: dict[str, Any] | None = None,
    maxlen_diff: dict[str, Any] | None = None,
    ctrl_ctx: dict[str, Any] | None = None,
    verified_summary: dict[str, Any] | None = None,
) -> list[str]:
    """Programmatically write clean booktabs .tex tables directly from verified JSON outputs."""
    tab_dir.mkdir(parents=True, exist_ok=True)
    runs = master["runs"]
    winner_arm = master["winner_arm"]
    written: list[str] = []

    def _write(fname: str, content: str) -> None:
        p = tab_dir / fname
        p.write_text(content, encoding="utf-8")
        written.append(str(p))

    # 1. tab_eda.tex
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Distribuição dos Atributos, Ancoragem e Mascaramento ($m_{ic}=0$) nas Bases Kaggle EN e Recife PT-BR}",
        r"\label{tab:eda}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"\textbf{Atributo} & \multicolumn{2}{c}{\textbf{Kaggle EN ($N=" + f"{kaggle_sum['dedup_stats']['kept_unique']:,}".replace(",", ".") + r"$)}} & \multicolumn{2}{c}{\textbf{ZAP Silver ($N=" + f"{zap_sum['partition_counts']['zap_silver']:,}".replace(",", ".") + r"$)}} & \multicolumn{2}{c}{\textbf{Gold ($N=" + str(iaa["n_gold"]) + r"$)}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r" & Pos. & Masc. (\%) & Pos. & Masc. (\%) & Pos. & Amb. \\",
        r"\midrule",
    ]
    s_tot = zap_sum["partition_counts"]["zap_silver"]
    for a in ATTRIBUTE_KEYS:
        ka = kaggle_sum["attributes"][a]
        sa = zap_sum["silver_attributes"][a]
        g_pos = iaa["positive_counts"][a]
        g_amb = iaa["ambiguous_masked_counts"][a]
        s_mask_pct = 100.0 * sa["masked_total"] / s_tot
        lines.append(
            f"{ATTR_SHORT[a]} & {ka['anchored_positive_total']} & {ka['masked_pct']:.1f}\\% & "
            f"{sa['anchored_pos']} & {s_mask_pct:.1f}\\% & {g_pos} & {g_amb} \\\\"
        )
    lines.extend(
        [
            r"\midrule",
            f"Área de serviço (aux.) & -- & -- & {zap_sum['silver_area_de_servico_pos']} & -- & {iaa['area_de_servico_positive']} & -- \\\\",
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
        ]
    )
    _write("tab_eda.tex", "\n".join(lines))

    # 2. tab_iaa.tex
    intra = iaa["intra_adjudicator_blind_40"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Consistência do Gold Set ($N=" + str(iaa["n_gold"]) + r"$): Reanotação Cega Intra-Adjudicador ($n=40$) e Acordo Pré-Adjudicação}",
        r"\label{tab:iaa}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"\textbf{Atributo} & \textbf{Sup.$+$} & \textbf{$P_o$ Cego} & \textbf{$\kappa$ Cego} & \textbf{$\text{AC}_1$ Cego} & \textbf{F1 Gemma/Hermes$^\dagger$} \\",
        r"\midrule",
    ]
    for a in ATTRIBUTE_KEYS:
        st = intra["per_attribute"][a]
        f1_g = runs["E7a_gemma4_12b@0.00_s42"]["per_attribute"][a]["f1_mean"]
        f1_h = runs["E7b_hermes4_14b@0.00_s42"]["per_attribute"][a]["f1_mean"]
        lines.append(
            f"{ATTR_SHORT[a]} & {iaa['positive_counts'][a]} & {st['po']:.3f} & {st['kappa']:.3f} & {st['gwet_ac1']:.3f} & {f1_g:.2f} / {f1_h:.2f} \\\\"
        )
    lines.extend(
        [
            r"\midrule",
            f"\\textbf{{Média}} & -- & \\textbf{{{intra['mean_po']:.3f}}} & \\textbf{{{intra['mean_kappa']:.3f}}} & \\textbf{{{intra['mean_gwet_ac1']:.3f}}} & \\textbf{{{runs['E7a_gemma4_12b@0.00_s42']['macro_f1_mean']:.2f} / {runs['E7b_hermes4_14b@0.00_s42']['macro_f1_mean']:.2f}}} \\\\",
            r"\midrule",
            r"\multicolumn{6}{l}{\scriptsize $^\dagger$LLMs atuaram na pré-anotação da fila de revisão; métricas são referência não-independente.} \\",
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
        ]
    )
    _write("tab_iaa.tex", "\n".join(lines))

    # 3. tab_main_results.tex (with leak-free inner-val column, E5c Cascade, full E6b grid, & separated LLM reference)
    def _cell(arm_id: str, frac: float, seed: int = 42, bold: bool = False) -> str:
        k = f"{arm_id}@{frac:.2f}_s{seed}"
        if k not in runs:
            return "--"
        r = runs[k]
        s = f"{r['macro_f1_mean']:.3f} $\\pm$ {r['macro_f1_sd']:.3f}"
        return f"\\textbf{{{s}}}" if bold else s

    supervised_rows = [
        ("E0a: Lexical (raw)", "E0a_lexical_raw_regex", [None, None, None, 1.0]),
        ("E0a: Lexical (+NegEx)", "E0a_lexical_negex_aware", [None, None, None, 1.0]),
        ("E0b: TF-IDF + Reg. Log.", "E0b_tfidf_logreg", [None, 0.25, 0.50, 1.0]),
        ("E1: XLM-R Direto (Controle)", "E1_xlmr_direct", [None, 0.25, 0.50, 1.0]),
        ("E2: XLM-R $\\leftarrow$ Kaggle Masc.", "E2_xlmr_kaggle_masked", [0.0, 0.25, 0.50, 1.0]),
        ("E3: XLM-R $\\leftarrow$ Kaggle Naïve AN", "E3_xlmr_kaggle_unmasked_an", [0.0, 0.25, None, 1.0]),
        ("E4: BERTimbau Direto", "E4_bertimbau_direct", [None, 0.25, 0.50, 1.0]),
        ("E5a: BERTimbau $\\leftarrow$ ZAP Silver", "E5a_bertimbau_zap_silver", [0.0, 0.25, 0.50, 1.0]),
        ("E5b: XLM-R $\\leftarrow$ ZAP Silver", "E5b_xlmr_zap_silver", [0.0, 0.25, 0.50, 1.0]),
        ("E5c: XLM-R $\\leftarrow$ Kaggle+Silver", "E5c_xlmr_kaggle_silver", [0.0, 0.25, 0.50, 1.0]),
        ("E6a: XLM-R + LoRA ($r=16$)", "E6a_xlmr_lora", [None, 0.25, None, 1.0]),
        (r"E6b: E2 + ASL ($m=0.10$)", "E6b_E2_xlmr_kaggle_masked_asl_m10", [None, 0.25, None, 1.0]),
        (r"E6b: E2 + ASL ($m=0.20$)", "E6b_E2_xlmr_kaggle_masked_asl_m20", [None, 0.25, None, 1.0]),
        (r"E6b: E5a + ASL ($m=0.10$)", "E6b_E5a_bertimbau_zap_silver_asl_m10", [None, 0.25, None, 1.0]),
        (r"E6b: E5a + ASL ($m=0.20$)", "E6b_E5a_bertimbau_zap_silver_asl_m20", [None, 0.25, None, 1.0]),
        (r"E6b: E5c + ASL ($m=0.10$)", "E6b_E5c_xlmr_kaggle_silver_asl_m10", [None, 0.25, None, 1.0]),
        (r"E6b: E5c + ASL ($m=0.20$)", "E6b_E5c_xlmr_kaggle_silver_asl_m20", [None, 0.25, None, 1.0]),
    ]
    llm_rows = [
        (r"E7a: Gemma-4-12B Zero-Shot$^\dagger$", "E7a_gemma4_12b", [0.0, None, None, None]),
        (r"E7b: Hermes-4-14B Zero-Shot$^\dagger$", "E7b_hermes4_14b", [0.0, None, None, None]),
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Matriz Causal em 5 Folds ($N=200$, \texttt{max\_length=512}) com Seleção sem Vazamento via Validação Interna}",
        r"\label{tab:main_results}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Braço Experimental} & \textbf{Zero-Shot} & \textbf{25\% Treino} & \textbf{50\% Treino} & \textbf{100\% Teste} & \textbf{Val. Int. (100\%)} & \textbf{F1 Micro} & \textbf{ECE Cal.} \\",
        r"\midrule",
    ]
    for label, arm_id, fracs in supervised_rows:
        is_w = arm_id == winner_arm
        lbl_fmt = f"\\textbf{{{label} (Venc.)}}" if is_w else label
        c0 = _cell(arm_id, 0.0) if fracs[0] is not None else "--"
        c25 = _cell(arm_id, 0.25) if fracs[1] is not None else "--"
        c50 = _cell(arm_id, 0.50) if fracs[2] is not None else "--"
        c100 = _cell(arm_id, 1.0, bold=is_w) if fracs[3] is not None else "--"
        ref_f = 1.0 if fracs[3] is not None else 0.0
        ref_k = f"{arm_id}@{ref_f:.2f}_s42"
        ival = "--"
        mic = "--"
        ece = "--"
        if ref_k in runs:
            rr = runs[ref_k]
            if rr.get("inner_val_macro_f1_mean") is not None:
                v_s = f"{rr['inner_val_macro_f1_mean']:.3f}"
                ival = f"\\textbf{{{v_s}}}" if is_w else v_s
            mic = f"{rr['micro_f1_mean']:.3f}"
            ece = f"{rr['ece_cal_mean']:.3f}"
        lines.append(f"{lbl_fmt} & {c0} & {c25} & {c50} & {c100} & {ival} & {mic} & {ece} \\\\")
    lines.extend(
        [
            r"\midrule",
            r"\multicolumn{8}{l}{\textit{Referência LLM Zero-Shot (Não-Independente — modelos atuaram na pré-adjudicação do Gold Set)}} \\",
        ]
    )
    for label, arm_id, _ in llm_rows:
        c0 = _cell(arm_id, 0.0)
        ref_k = f"{arm_id}@0.00_s42"
        mic = f"{runs[ref_k]['micro_f1_mean']:.3f}" if ref_k in runs else "--"
        ece = f"{runs[ref_k]['ece_cal_mean']:.3f}" if ref_k in runs else "--"
        lines.append(f"{label} & {c0} & -- & -- & -- & -- & {mic} & {ece} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    _write("tab_main_results.tex", "\n".join(lines))

    # 4. tab_per_attr.tex (Winner + E5a + E2 + TF-IDF + Lavanderia sensitivity)
    wk = master["winner_key"]
    e2k = "E2_xlmr_kaggle_masked@1.00_s42"
    e5ak = "E5a_bertimbau_zap_silver@1.00_s42"
    w_short = _short_arm_label(winner_arm)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Desempenho por Atributo (5 Folds, 100\%) e Sensibilidade Lavanderia vs. Área de Serviço}",
        r"\label{tab:per_attr}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        f"\\textbf{{Atributo}} & \\textbf{{P ({w_short})}} & \\textbf{{R ({w_short})}} & \\textbf{{F1 ({w_short})}} & \\textbf{{F1 (E5a)}} & \\textbf{{F1 (E2)}} & \\textbf{{F1 (TF-IDF)}} \\\\",
        r"\midrule",
    ]
    for a in ATTRIBUTE_KEYS:
        pa = runs[wk]["per_attribute"][a]
        f1_e5a = runs[e5ak]["per_attribute"][a]["f1_mean"] if e5ak in runs else 0.0
        f1_e2 = runs[e2k]["per_attribute"][a]["f1_mean"]
        f1_tf = runs["E0b_tfidf_logreg@1.00_s42"]["per_attribute"][a]["f1_mean"]
        lines.append(
            f"{ATTR_SHORT[a]} & {pa['precision_mean']:.3f} & {pa['recall_mean']:.3f} & "
            f"\\textbf{{{pa['f1_mean']:.3f}}} & {f1_e5a:.3f} & {f1_e2:.3f} & {f1_tf:.3f} \\\\"
        )
    ls_w = lav_sens.get(f"{winner_arm}@1.00", {})
    if ls_w:
        s_f1 = ls_w["strict_lavanderia"]["f1"]
        u_f1 = ls_w["union_lavanderia_plus_area_servico"]["f1"]
        lines.extend(
            [
                r"\midrule",
                f"\\multicolumn{{7}}{{l}}{{\\textit{{Sensibilidade (Vencedor):}} Lavanderia estrita F1={s_f1:.3f} vs. $\\cup$ Área serv. F1={u_f1:.3f}}} \\\\",
            ]
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    _write("tab_per_attr.tex", "\n".join(lines))

    # 5. tab_ablations.tex (Separating N_stress=140 vs Full Gold N=200 OOF + Controlled Context + LOO + LoRA)
    lora_folds = [x for s in (42, 102, 202) if f"E6a_xlmr_lora@0.25_s{s}" in runs for x in runs[f"E6a_xlmr_lora@0.25_s{s}"]["fold_macro_f1s"]]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Estresse de Negação ($N_{\text{stress}}=" + str(stress["n_stress_listings"]) + r"$) vs. Gold Completo OOF ($N=200$), Contexto Controlado e LOO ERASER}",
        r"\label{tab:ablations}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"\textbf{Modelo / Subconjunto (Denominador)} & \textbf{F1 Macro} & \textbf{F1 Micro} & \textbf{FPR Armadilhas} \\",
        r"\midrule",
        r"\multicolumn{4}{l}{\textit{Subconjunto de Estresse de Negação/Ambiguidade ($N_{\text{stress}}=" + str(stress["n_stress_listings"]) + r"$, 113 pares armadilha)}} \\",
    ]
    stress_names = [
        ("E0a_lexical_raw_regex@1.00", "Lexical Raw Regex"),
        ("E0a_lexical_negex_aware@1.00", "Lexical + NegEx"),
        ("E0b_tfidf_logreg@1.00", "TF-IDF + Reg. Log."),
        ("E2_xlmr_kaggle_masked@1.00", "XLM-R + Kaggle (E2)"),
        ("E5a_bertimbau_zap_silver@1.00", "BERTimbau + Silver (E5a)"),
        ("E5c_xlmr_kaggle_silver@1.00", "XLM-R + Cascata (E5c Puro)"),
        (f"{winner_arm}@1.00", "Modelo Vencedor"),
    ]
    seen_s = set()
    for sk, slbl in stress_names:
        if sk in stress["models"] and sk not in seen_s:
            seen_s.add(sk)
            sm = stress["models"][sk]
            lines.append(f"{slbl} & {sm['stress_macro_f1']:.3f} & {sm['stress_micro_f1']:.3f} & {sm['trap_fpr']:.3f} \\\\")
    if verified_summary and "reconciled_metrics" in verified_summary:
        hyb_st = verified_summary["reconciled_metrics"].get("e5c_hybrid_negex_stress_N140")
        if hyb_st:
            lines.append(f"E5c + Guarda NegEx (Estresse) & {hyb_st['stress_macro_f1']:.3f} & {hyb_st['stress_micro_f1']:.3f} & {hyb_st['trap_fpr']:.3f} \\\\")

    lines.extend([
        r"\midrule",
        r"\multicolumn{4}{l}{\textit{Gold Set Completo OOF ($N=200$, $1.113$ células ativas)}} \\",
    ])
    if hybrid_res:
        lines.append(
            f"E5c Puro OOF ($N=200$) & {hybrid_res['pure_neural_oof_macro_f1']:.3f} & {hybrid_res['pure_neural_oof_micro_f1']:.3f} & {hybrid_res['pure_neural_trap_fpr']:.3f} \\\\"
        )
        lines.append(
            f"E5c + Guarda NegEx OOF ($N=200$) & {hybrid_res['hybrid_oof_macro_f1']:.3f} & {hybrid_res['hybrid_oof_micro_f1']:.3f} & {hybrid_res['hybrid_trap_fpr']:.3f} \\\\"
        )
    lines.append(r"\midrule")
    if ctrl_ctx and "e5c_controlled_by_fraction" in ctrl_ctx:
        c100 = ctrl_ctx["e5c_controlled_by_fraction"]["1.00"]
        lines.append(
            f"\\multicolumn{{4}}{{l}}{{Ablação Controlada E5c (256$\\rightarrow$512 tok): F1 {c100['e5c_256_fold_macro_mean']:.3f} $\\rightarrow$ {c100['e5c_512_fold_macro_mean']:.3f} ($\\Delta={c100['delta_fold_macro_pp']:+.2f}$ p.p.)}} \\\\"
        )
    if maxlen_diff and "winner_256_vs_512" in maxlen_diff:
        wd = maxlen_diff["winner_256_vs_512"]
        lines.append(
            f"\\multicolumn{{4}}{{l}}{{Ganho Combinado (E2+ASL 256 $\\rightarrow$ E5c 512): {wd['f1_256']:.3f} $\\rightarrow$ {wd['f1_512']:.3f} ($\\Delta={wd['delta']*100:+.2f}$ p.p.)}} \\\\"
        )
    lines.extend(
        [
            f"\\multicolumn{{4}}{{l}}{{LOO ERASER ($n={loo['n_explained_total']}$ pred. $+$): Comp.={loo['overall_comprehensiveness']:.3f}, Suf.={loo['overall_sufficiency']:.3f}}} \\\\",
            f"\\multicolumn{{4}}{{l}}{{LoRA 25\\% (3 sem. $\\times$ 5 folds): F1={np.mean(lora_folds):.3f} $\\pm$ {np.std(lora_folds, ddof=1):.3f}}} \\\\",
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
        ]
    )
    _write("tab_ablations.tex", "\n".join(lines))

    # 6. tab_discrepancy_ppi.tex (3 levels + Exploratory Independent-f PPI++)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Auditoria de 3 Níveis no Pool ($N=" + str(disc_ppi["n_pool"]) + r"$) e PPI++ Exploratório ($f_{zs}$ Indep.)}",
        r"\label{tab:discrepancy_ppi}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"\textbf{Atributo} & \textbf{Recup. (\%)} & \textbf{Omissão (\%)} & \textbf{Contrad. (\%)} & \textbf{Clássico IC95} & \textbf{PPI++ Explor. IC95} & \textbf{$\Delta$Var} \\",
        r"\midrule",
    ]
    ppi_prev_map = disc_ppi.get("ppi_prevalence_exploratory_independent_f", disc_ppi.get("ppi_prevalence_unbiased", disc_ppi["ppi_prevalence"]))
    for a in ATTRIBUTE_KEYS:
        pd_a = disc_ppi["pool_discrepancy_counts"][a]
        pp = ppi_prev_map[a]
        c_str = f"{pp['theta_classical']*100:.1f} $\\pm$ {pp['ci_width_classical']*50:.1f}"
        p_str = f"{pp['theta_ppi']*100:.1f} $\\pm$ {pp['ci_width_ppi']*50:.1f}"
        c_pct = pd_a.get("explicit_contradiction_pct", 0.0)
        lines.append(
            f"{ATTR_SHORT[a]} & {pd_a['text_only_recovery_pct']:.1f}\\% & {pd_a['unanchored_metadata_pct']:.1f}\\% & "
            f"{c_pct:.2f}\\% & {c_str} & {p_str} & -{pp['variance_reduction_pct']:.1f}\\% \\\\"
        )
    lines.extend([
        r"\midrule",
        r"\multicolumn{7}{l}{\scriptsize Nota: PPI++ usa $f_{zs}$ independente em $n=95$ (\texttt{uniform\_recife}) e $N=1743$; estimativa exploratória (ver Seção~IX).} \\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ])
    _write("tab_discrepancy_ppi.tex", "\n".join(lines))

    # 7. tab_onnx_cost.tex
    wk = master["winner_key"]
    bc = onnx_bench.get("benchmark_conditions", {})
    tok_pad = bc.get("tokenization_padded_ms_per_listing")
    n_thr = bc.get("threads_intra_op", 4)
    w_runs = bc.get("warmup_runs", 5)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Custo Computacional, Tamanho de Artefato e Equivalência Numérica em Condições Iguais}",
        r"\label{tab:onnx_cost}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"\textbf{Artefato / Motor} & \textbf{Tamanho} & \textbf{Latência / Anúncio} & \textbf{$\Delta$ Prob. Máx.} & \textbf{F1 Macro} \\",
        r"\midrule",
        f"PyTorch CPU ({_short_arm_label(winner_arm)}, {n_thr}T) & -- & {onnx_bench['pytorch_cpu_ms_per_listing']:.1f} ms & 0.0000 & {runs[wk]['macro_f1_mean']:.3f} \\\\",
        f"ONNX FP32 (CPU, {n_thr}T, certif.) & {onnx_bench['fp32_size_mb']:.1f} MB & {onnx_bench['onnx_fp32_cpu_ms_per_listing']:.1f} ms & {onnx_bench['max_prob_diff_fp32_vs_pytorch']:.5f} & {runs[wk]['macro_f1_mean']:.3f} \\\\",
        f"ONNX INT8 Dinâmico (CPU, {n_thr}T, F6) & {onnx_bench['int8_size_mb']:.1f} MB & {onnx_bench['onnx_int8_cpu_ms_per_listing']:.1f} ms & {onnx_bench['max_prob_diff_int8_vs_pytorch']:.5f} & -- \\\\",
        f"Gemma-4-12B Q4\\_K\\_M (GPU)$^\\dagger$ & 6.7 GB & {stage3_perf['gemma4_perf']['mean_latency_sec']*1000:.0f} ms & -- & {runs['E7a_gemma4_12b@0.00_s42']['macro_f1_mean']:.3f} \\\\",
        f"Hermes-4-14B Q4\\_K\\_M (GPU)$^\\dagger$ & 8.4 GB & {stage3_perf['hermes4_perf']['mean_latency_sec']*1000:.0f} ms & -- & {runs['E7b_hermes4_14b@0.00_s42']['macro_f1_mean']:.3f} \\\\",
        r"\midrule",
        f"\\multicolumn{{5}}{{l}}{{\\scriptsize CPU: $N=50$, batch=1, {n_thr} threads, warmup={w_runs}, seq=512 (tokenização separada: {tok_pad if tok_pad is not None else 0.0:.2f} ms/item).}} \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    _write("tab_onnx_cost.tex", "\n".join(lines))

    # 8. tab_significance.tex (Paired 10k bootstrap + out-of-lexicon paraphrase recall)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Testes Emparelhados de Bootstrap ($B=10.000$) e Recall em Paráfrases Fora do Léxico}",
        r"\label{tab:significance}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"\textbf{Comparação Emparelhada (OOF)} & \textbf{$\Delta$F1} & \textbf{IC 95\%} & \textbf{$p$-valor} & \textbf{Sig.} \\",
        r"\midrule",
    ]
    if sig_tests:
        seen_sig: set[tuple[str, str]] = set()
        for row in sig_tests.get("comparisons", []):
            sig_key = (row["arm_a"], row["arm_b"])
            if sig_key in seen_sig:
                continue
            seen_sig.add(sig_key)
            sig_lbl = "Sim ($p<0,05$)" if row["significant_p005"] else "Não"
            ci_s = f"[{row['ci95_low']:+.3f}, {row['ci95_high']:+.3f}]"
            lines.append(
                f"{tex_escape(row['comparison'])} & {row['delta_macro_f1']:+.4f} & {ci_s} & {row['p_value_two_sided']:.4f} & {sig_lbl} \\\\"
            )
    if paraphrase_res:
        lines.append(r"\midrule")
        n_nl = paraphrase_res["n_nonlexical_positives"]
        p_models = paraphrase_res["models"]
        n_p = p_models.get("E0a_lexical_negex_aware@1.00")
        w_p = p_models.get(f"{winner_arm}@1.00")
        e5a_p = p_models.get("E5a_bertimbau_zap_silver@1.00")
        e2_p = p_models.get("E2_xlmr_kaggle_masked@1.00")
        if w_p and n_p and e5a_p and e2_p:
            lines.append(
                f"\\multicolumn{{5}}{{l}}{{Recall Paráfrases ($n={n_nl}$ fora NegEx): NegEx={n_p['paraphrase_recall']*100:.1f}\\%, Venc.={w_p['paraphrase_recall']*100:.1f}\\%, E5a={e5a_p['paraphrase_recall']*100:.1f}\\%, E2={e2_p['paraphrase_recall']*100:.1f}\\%}} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    _write("tab_significance.tex", "\n".join(lines))

    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-only", action="store_true", help="Regenerate figures and .tex tables from existing JSON/parquet outputs.")
    args = parser.parse_args()

    root = get_project_root()
    exp_cfg = load_experiments()
    tax_cfg = load_taxonomy()

    proc_dir = root / "data" / "processed"
    res_dir = root / "artifacts" / "results"
    eda_dir = root / "artifacts" / "eda"
    ckpt_dir = root / "artifacts" / "checkpoints"
    fig_dir = root / "artifacts" / "figures"
    tab_dir = root / "artifacts" / "tables"
    gate_dir = root / "artifacts" / "gates"

    df_gold = pd.read_parquet(proc_dir / "recife_gold_folds.parquet")
    df_pool = pd.read_parquet(proc_dir / "recife_unlabeled_pool.parquet")
    df_oof = pd.read_parquet(res_dir / "oof_predictions.parquet")

    master = json.loads((res_dir / "master_metrics.json").read_text(encoding="utf-8"))
    kaggle_sum = json.loads((eda_dir / "kaggle_summary.json").read_text(encoding="utf-8"))
    zap_sum = json.loads((eda_dir / "zap_summary.json").read_text(encoding="utf-8"))
    iaa = json.loads((eda_dir / "iaa_report.json").read_text(encoding="utf-8"))
    stage3_perf = json.loads((eda_dir / "adjudication_queue.json").read_text(encoding="utf-8"))

    arch_256_path = res_dir / "master_metrics_maxlen256_archive.json"
    arch_256 = json.loads(arch_256_path.read_text(encoding="utf-8")) if arch_256_path.exists() else None

    winner_arm = master["winner_arm"]

    print("[Stage 6] 1/9 Calibration curves & OOF error audit...")
    cal_info = compute_oof_calibration_curve(df_oof, df_gold, winner_arm, fraction=1.0, seed=42)

    if args.render_only:
        lav_sens = json.loads((res_dir / "lavanderia_sensitivity.json").read_text(encoding="utf-8"))
        stress = json.loads((res_dir / "negation_stress.json").read_text(encoding="utf-8"))
        loo = json.loads((res_dir / "loo_eraser.json").read_text(encoding="utf-8"))
        disc_ppi = json.loads((res_dir / "discrepancy_ppi.json").read_text(encoding="utf-8"))
        onnx_bench = json.loads((res_dir / "onnx_benchmark.json").read_text(encoding="utf-8"))
        sig_tests = json.loads((res_dir / "significance_tests.json").read_text(encoding="utf-8")) if (res_dir / "significance_tests.json").exists() else None
        paraphrase_res = json.loads((res_dir / "paraphrase_audit.json").read_text(encoding="utf-8")) if (res_dir / "paraphrase_audit.json").exists() else None
        hybrid_res = json.loads((res_dir / "hybrid_guard.json").read_text(encoding="utf-8")) if (res_dir / "hybrid_guard.json").exists() else None
        maxlen_diff = json.loads((res_dir / "maxlen_comparison_256_vs_512.json").read_text(encoding="utf-8")) if (res_dir / "maxlen_comparison_256_vs_512.json").exists() else None
        ctrl_ctx = json.loads((res_dir / "controlled_context_ablation_e5c.json").read_text(encoding="utf-8")) if (res_dir / "controlled_context_ablation_e5c.json").exists() else None
        verified_sum = json.loads((res_dir / "verified_metrics_summary.json").read_text(encoding="utf-8")) if (res_dir / "verified_metrics_summary.json").exists() else None
        print("[Stage 6] --render-only: regenerating IEEE & Vereda figures and 8 .tex tables...")
        generate_figures(fig_dir, master, cal_info, lav_sens, stress, disc_ppi, arch_256=arch_256, onnx_bench=onnx_bench, ctrl_ctx=ctrl_ctx)
        generate_vereda_figures(fig_dir, master, cal_info, disc_ppi, arch_256=arch_256, onnx_bench=onnx_bench, ctrl_ctx=ctrl_ctx)
        generate_latex_tables(
            tab_dir,
            kaggle_sum,
            zap_sum,
            iaa,
            master,
            lav_sens,
            stress,
            loo,
            disc_ppi,
            onnx_bench,
            stage3_perf,
            sig_tests=sig_tests,
            paraphrase_res=paraphrase_res,
            hybrid_res=hybrid_res,
            maxlen_diff=maxlen_diff,
            ctrl_ctx=ctrl_ctx,
            verified_summary=verified_sum,
        )
        return

    error_audit = categorize_oof_errors(cal_info["merged"], tax_cfg)
    (res_dir / "error_audit.json").write_text(json.dumps(error_audit, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[Stage 6] 2/9 Paired bootstrap significance tests (10k resamples)...")
    cand_pairs = [
        ("Vencedor vs. Lexical+NegEx", winner_arm, 1.0, "E0a_lexical_negex_aware", 1.0),
        ("Vencedor vs. TF-IDF LogReg", winner_arm, 1.0, "E0b_tfidf_logreg", 1.0),
        ("Vencedor vs. XLM-R Direto (E1)", winner_arm, 1.0, "E1_xlmr_direct", 1.0),
        ("Vencedor vs. XLM-R+Kaggle (E2)", winner_arm, 1.0, "E2_xlmr_kaggle_masked", 1.0),
        ("Vencedor vs. BERTimbau Direto (E4)", winner_arm, 1.0, "E4_bertimbau_direct", 1.0),
        ("Vencedor vs. BERT+Silver (E5a)", winner_arm, 1.0, "E5a_bertimbau_zap_silver", 1.0),
        ("Vencedor vs. XLM-R+Silver (E5b)", winner_arm, 1.0, "E5b_xlmr_zap_silver", 1.0),
        ("Vencedor vs. XLM-R+Cascata (E5c)", winner_arm, 1.0, "E5c_xlmr_kaggle_silver", 1.0),
        ("E2 Masc. vs. E3 Naive (Zero-Shot)", "E2_xlmr_kaggle_masked", 0.0, "E3_xlmr_kaggle_unmasked_an", 0.0),
        ("E5c Cascata vs. E5b Silver (100%)", "E5c_xlmr_kaggle_silver", 1.0, "E5b_xlmr_zap_silver", 1.0),
        ("E5c Cascata vs. E1 Direto (25%)", "E5c_xlmr_kaggle_silver", 0.25, "E1_xlmr_direct", 0.25),
        ("E5a Silver vs. E4 Direto (100%)", "E5a_bertimbau_zap_silver", 1.0, "E4_bertimbau_direct", 1.0),
    ]
    dedup_pairs = [p for p in cand_pairs if not (p[1] == p[3] and abs(p[2] - p[4]) < 1e-6)]
    sig_tests = compute_paired_bootstrap_significance(df_oof, df_gold, dedup_pairs, n_boot=10000, seed=42)
    (res_dir / "significance_tests.json").write_text(json.dumps(sig_tests, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[Stage 6] 3/9 Non-lexical paraphrase recall & hybrid NegEx guard...")
    para_arms: list[tuple[str, float]] = [
        ("E0a_lexical_negex_aware", 1.0),
        ("E0b_tfidf_logreg", 1.0),
        ("E1_xlmr_direct", 1.0),
        ("E2_xlmr_kaggle_masked", 1.0),
        ("E4_bertimbau_direct", 1.0),
        ("E5a_bertimbau_zap_silver", 1.0),
        ("E5b_xlmr_zap_silver", 1.0),
        ("E5c_xlmr_kaggle_silver", 1.0),
        (winner_arm, 1.0),
    ]
    seen_pa: set[tuple[str, float]] = set()
    para_arms_dedup = [x for x in para_arms if not (x in seen_pa or seen_pa.add(x))]
    paraphrase_res = compute_paraphrase_audit(df_oof, df_gold, tax_cfg, para_arms_dedup)
    (res_dir / "paraphrase_audit.json").write_text(json.dumps(paraphrase_res, indent=2, ensure_ascii=False), encoding="utf-8")

    hybrid_res = evaluate_hybrid_negex_guard(df_oof, df_gold, tax_cfg, winner_arm)
    (res_dir / "hybrid_guard.json").write_text(json.dumps(hybrid_res, indent=2, ensure_ascii=False), encoding="utf-8")

    maxlen_diff: dict[str, Any] = {}
    if arch_256 and "runs" in arch_256:
        runs_512 = master["runs"]
        runs_256 = arch_256["runs"]
        shared = {}
        for k, r512 in runs_512.items():
            if k in runs_256:
                shared[k] = {
                    "f1_256": runs_256[k]["macro_f1_mean"],
                    "f1_512": r512["macro_f1_mean"],
                    "delta": round(r512["macro_f1_mean"] - runs_256[k]["macro_f1_mean"], 4),
                }
        w256 = runs_256.get(master["winner_key"]) or runs_256[arch_256["winner_key"]]
        w512 = runs_512[master["winner_key"]]
        maxlen_diff = {
            "archive_winner_key_256": arch_256["winner_key"],
            "new_winner_key_512": master["winner_key"],
            "winner_256_vs_512": {
                "f1_256": w256["macro_f1_mean"],
                "f1_512": w512["macro_f1_mean"],
                "delta": round(w512["macro_f1_mean"] - w256["macro_f1_mean"], 4),
            },
            "shared_arms": shared,
        }
        (res_dir / "maxlen_comparison_256_vs_512.json").write_text(json.dumps(maxlen_diff, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[Stage 6] 4/9 Lavanderia vs Area de Servico sensitivity...")
    lav_arms = [
        ("E0a_lexical_negex_aware", 1.0),
        ("E0b_tfidf_logreg", 1.0),
        ("E2_xlmr_kaggle_masked", 1.0),
        ("E5a_bertimbau_zap_silver", 1.0),
        ("E5c_xlmr_kaggle_silver", 1.0),
        (winner_arm, 1.0),
    ]
    seen_la: set[tuple[str, float]] = set()
    lav_sens = compute_lavanderia_sensitivity(
        df_oof,
        df_gold,
        [x for x in lav_arms if not (x in seen_la or seen_la.add(x))],
    )
    (res_dir / "lavanderia_sensitivity.json").write_text(json.dumps(lav_sens, indent=2), encoding="utf-8")

    print("[Stage 6] 5/9 Negation & paraphrase stress suite...")
    stress_arms = [
        ("E0a_lexical_raw_regex", 1.0),
        ("E0a_lexical_negex_aware", 1.0),
        ("E0b_tfidf_logreg", 1.0),
        ("E2_xlmr_kaggle_masked", 1.0),
        ("E5a_bertimbau_zap_silver", 1.0),
        ("E5c_xlmr_kaggle_silver", 1.0),
        (winner_arm, 1.0),
    ]
    seen_st: set[tuple[str, float]] = set()
    stress = evaluate_negation_stress_suite(
        df_oof,
        df_gold,
        tax_cfg,
        [x for x in stress_arms if not (x in seen_st or seen_st.add(x))],
    )
    (res_dir / "negation_stress.json").write_text(json.dumps(stress, indent=2), encoding="utf-8")

    print("[Stage 6] 6/9 OOF Leave-One-Out ERASER rationales...")
    loo = run_oof_loo_eraser(
        df_gold,
        ckpt_dir / "winner_folds",
        max_len=int(exp_cfg["training"]["max_length"]),
        bs=int(exp_cfg["training"]["batch_size"]),
    )
    (res_dir / "loo_eraser.json").write_text(json.dumps(loo, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[Stage 6] 7/9 Recife Unlabeled Pool 3-level discrepancy audit + PPI++ + DuckDB...")
    disc_ppi = run_pool_discrepancy_and_ppi(
        root,
        df_gold,
        df_oof,
        df_pool,
        winner_arm,
        ckpt_dir / "vereda_winner",
        exp_cfg,
    )
    (res_dir / "discrepancy_ppi.json").write_text(json.dumps(disc_ppi, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[Stage 6] 8/9 ONNX export & INT8 dynamic quantization benchmark...")
    prod_meta = json.loads((ckpt_dir / "vereda_winner" / "vereda_model_meta.json").read_text(encoding="utf-8"))
    onnx_bench = export_and_benchmark_onnx(
        checkpoint_dir=ckpt_dir / "vereda_winner",
        output_dir=ckpt_dir / "onnx",
        sample_texts=df_pool["description_clean"].head(50).tolist(),
        max_length=int(exp_cfg["training"]["max_length"]),
        temperature_tau=float(prod_meta.get("prod_tau", 1.0)),
        max_prob_diff_tolerance=float(exp_cfg["audit"]["onnx_max_prob_diff_tolerance"]),
    )
    (res_dir / "onnx_benchmark.json").write_text(json.dumps(onnx_bench, indent=2), encoding="utf-8")

    print("[Stage 6] 9/9 Generating IEEE + Vereda figures and 8 .tex tables...")
    figs = generate_figures(fig_dir, master, cal_info, lav_sens, stress, disc_ppi, arch_256=arch_256, onnx_bench=onnx_bench)
    vfigs = generate_vereda_figures(fig_dir, master, cal_info, disc_ppi, arch_256=arch_256, onnx_bench=onnx_bench)
    tabs = generate_latex_tables(
        tab_dir,
        kaggle_sum,
        zap_sum,
        iaa,
        master,
        lav_sens,
        stress,
        loo,
        disc_ppi,
        onnx_bench,
        stage3_perf,
        sig_tests=sig_tests,
        paraphrase_res=paraphrase_res,
        hybrid_res=hybrid_res,
        maxlen_diff=maxlen_diff if maxlen_diff else None,
    )

    print("[Stage 6] Running pytest unit & integration suite...")
    pt = subprocess.run(
        [sys.executable, "-m", "pytest", "-v"],
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    print(pt.stdout)
    if pt.stderr:
        print(pt.stderr)

    onnx_fp32_ok = onnx_bench["max_prob_diff_fp32_vs_pytorch"] < 1e-3
    onnx_int8_ok = onnx_bench["int8_within_tolerance"]
    gate_checks = {
        "pytest_100pct_green": pt.returncode == 0,
        "onnx_equivalent_within_tol_or_f6_fp32": bool(onnx_int8_ok or onnx_fp32_ok),
        "all_5_figures_generated": len(figs) == 10,
        "all_5_vereda_figures_generated": len(vfigs) == 5,
        "all_8_tex_tables_generated": len(tabs) == 8,
        "significance_and_hybrid_audits_saved": (res_dir / "significance_tests.json").exists() and (res_dir / "hybrid_guard.json").exists(),
        "duckdb_reports_saved": Path(disc_ppi["duckdb_path"]).exists(),
    }
    passed = all(gate_checks.values())
    gate_report = {
        "gate": "G6",
        "passed": passed,
        "checks": gate_checks,
        "onnx_int8_max_diff": onnx_bench["max_prob_diff_int8_vs_pytorch"],
        "onnx_fp32_max_diff": onnx_bench["max_prob_diff_fp32_vs_pytorch"],
        "fallback_f6_triggered": onnx_bench["fallback_f6_triggered"],
        "pytest_returncode": pt.returncode,
        "n_figures": len(figs),
        "n_vereda_figures": len(vfigs),
        "n_tables": len(tabs),
    }
    (gate_dir / "gate_G6.json").write_text(json.dumps(gate_report, indent=2), encoding="utf-8")
    print(json.dumps(gate_report, indent=2))
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
