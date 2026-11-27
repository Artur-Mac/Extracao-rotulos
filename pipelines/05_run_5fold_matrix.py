"""Stage 5: Full 5-fold causal experimental matrix (E0-E7), Mosbach schedule, LoRA, ASL, Temp Scaling -> Gate G5."""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

from vereda_evidence.calibration import TemperatureScaler, evaluate_calibration, stable_sigmoid
from vereda_evidence.config import get_project_root, load_experiments
from vereda_evidence.metrics import compute_masked_multilabel_metrics
from vereda_evidence.models.lexical import LexicalNegExExtractor
from vereda_evidence.models.linear import TfidfLinearExtractor
from vereda_evidence.models.transformer import MultiLabelMaskedTransformer
from vereda_evidence.schemas import ATTRIBUTE_KEYS
from vereda_evidence.storage import extract_label_and_mask_arrays, save_parquet


def ensure_frozen_gold_folds(proc_dir: Path, n_folds: int = 5, seed: int = 42) -> pd.DataFrame:
    folds_pq = proc_dir / "recife_gold_folds.parquet"
    if folds_pq.exists():
        return pd.read_parquet(folds_pq)
    df_gold = pd.read_parquet(proc_dir / "recife_gold.parquet").reset_index(drop=True)
    y_mat, _ = extract_label_and_mask_arrays(df_gold)
    mskf = MultilabelStratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_ids = np.zeros(len(df_gold), dtype=int)
    for f_idx, (_, te_idx) in enumerate(mskf.split(np.zeros(len(df_gold)), y_mat)):
        fold_ids[te_idx] = f_idx
    df_gold["fold"] = fold_ids
    save_parquet(df_gold, folds_pq)
    return df_gold


def split_inner_train_val(
    df_trainval: pd.DataFrame,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """80/20 stratified split inside non-test folds (never touches test fold)."""
    y_tv, _ = extract_label_and_mask_arrays(df_trainval)
    mskf = MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    tr_idx, va_idx = next(mskf.split(np.zeros(len(df_trainval)), y_tv))
    return (
        df_trainval.iloc[tr_idx].reset_index(drop=True),
        df_trainval.iloc[va_idx].reset_index(drop=True),
    )


def subsample_stratified_fraction(
    df_inner_train: pd.DataFrame,
    fraction: float,
    seed: int,
) -> pd.DataFrame:
    """Subsample 25% or 50% of inner_train preserving multi-label representation."""
    if fraction >= 0.999:
        return df_inner_train
    y_tr, m_tr = extract_label_and_mask_arrays(df_inner_train)
    mskf = MultilabelStratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    folds = [idx for _, idx in mskf.split(np.zeros(len(df_inner_train)), y_tr)]
    if fraction <= 0.26:
        chosen = list(folds[0])
    else:
        chosen = list(folds[0]) + list(folds[1])

    # Ensure every attribute has at least 1 unmasked positive if available in df_inner_train
    chosen_set = set(chosen)
    for j in range(len(ATTRIBUTE_KEYS)):
        cur_pos = sum(1 for i in chosen if y_tr[i, j] == 1 and m_tr[i, j] == 1)
        if cur_pos == 0:
            avail = [i for i in range(len(df_inner_train)) if i not in chosen_set and y_tr[i, j] == 1 and m_tr[i, j] == 1]
            if avail:
                chosen.append(avail[0])
                chosen_set.add(avail[0])

    return df_inner_train.iloc[sorted(chosen)].reset_index(drop=True)


def aggregate_fold_results(
    fold_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate per-fold metrics into mean ± SD across folds."""
    macros = [r["metrics"]["macro_f1"] for r in fold_records]
    micros = [r["metrics"]["micro_f1"] for r in fold_records]
    ece_raws = [r["calibration"]["ece_raw"] for r in fold_records]
    ece_cals = [r["calibration"]["ece_calibrated"] for r in fold_records]
    brier_raws = [r["calibration"]["brier_raw"] for r in fold_records]
    brier_cals = [r["calibration"]["brier_calibrated"] for r in fold_records]
    taus = [r["calibration"]["temperature_tau"] for r in fold_records]

    per_attr_agg: dict[str, dict[str, float]] = {}
    for attr in ATTRIBUTE_KEYS:
        ps = [r["metrics"]["per_attribute"][attr]["precision"] for r in fold_records]
        rs = [r["metrics"]["per_attribute"][attr]["recall"] for r in fold_records]
        f1s = [r["metrics"]["per_attribute"][attr]["f1"] for r in fold_records]
        sup = [r["metrics"]["per_attribute"][attr]["support_pos"] for r in fold_records]
        per_attr_agg[attr] = {
            "precision_mean": float(np.mean(ps)),
            "precision_sd": float(np.std(ps, ddof=1)) if len(ps) > 1 else 0.0,
            "recall_mean": float(np.mean(rs)),
            "recall_sd": float(np.std(rs, ddof=1)) if len(rs) > 1 else 0.0,
            "f1_mean": float(np.mean(f1s)),
            "f1_sd": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
            "support_pos_total": int(np.sum(sup)),
        }

    vrams = [r.get("train_info", {}).get("peak_vram_gb", 0.0) for r in fold_records]
    secs = [r.get("train_info", {}).get("train_seconds", 0.0) for r in fold_records]
    inner_vals = [
        float(r["train_info"]["best_val_macro_f1"])
        for r in fold_records
        if isinstance(r.get("train_info"), dict) and "best_val_macro_f1" in r["train_info"]
    ]

    return {
        "n_folds": len(fold_records),
        "macro_f1_mean": float(np.mean(macros)),
        "macro_f1_sd": float(np.std(macros, ddof=1)) if len(macros) > 1 else 0.0,
        "inner_val_macro_f1_mean": float(np.mean(inner_vals)) if inner_vals else None,
        "inner_val_macro_f1_sd": float(np.std(inner_vals, ddof=1)) if len(inner_vals) > 1 else 0.0,
        "micro_f1_mean": float(np.mean(micros)),
        "micro_f1_sd": float(np.std(micros, ddof=1)) if len(micros) > 1 else 0.0,
        "ece_raw_mean": float(np.mean(ece_raws)),
        "ece_cal_mean": float(np.mean(ece_cals)),
        "brier_raw_mean": float(np.mean(brier_raws)),
        "brier_cal_mean": float(np.mean(brier_cals)),
        "tau_mean": float(np.mean(taus)),
        "tau_sd": float(np.std(taus, ddof=1)) if len(taus) > 1 else 0.0,
        "peak_vram_gb_max": float(np.max(vrams)) if vrams else 0.0,
        "train_seconds_total": float(np.sum(secs)) if secs else 0.0,
        "per_attribute": per_attr_agg,
        "fold_macro_f1s": [float(x) for x in macros],
    }


def main() -> None:
    root = get_project_root()
    exp_cfg = load_experiments()
    proc_dir = root / "data" / "processed"
    ckpt_dir = root / "artifacts" / "checkpoints"
    res_dir = root / "artifacts" / "results"
    gate_dir = root / "artifacts" / "gates"
    res_dir.mkdir(parents=True, exist_ok=True)
    gate_dir.mkdir(parents=True, exist_ok=True)

    tr_cfg = exp_cfg["training"]
    seed = int(exp_cfg["seed"])
    n_folds = int(tr_cfg["n_folds"])
    max_len = int(tr_cfg["max_length"])
    bs = int(tr_cfg["batch_size"])
    grad_accum = int(tr_cfg.get("gradient_accumulation_steps", 1))
    lr_full = float(tr_cfg["lr_full"])
    lr_lora = float(tr_cfg["lr_lora"])
    lr_fallback = float(tr_cfg["lr_fallback"])
    wd = float(tr_cfg["weight_decay"])
    warmup = float(tr_cfg["warmup_ratio"])
    thr = float(tr_cfg["decision_threshold"])
    mosbach_epochs = {float(k): int(v) for k, v in tr_cfg["mosbach_epochs"].items()}

    df_gold = ensure_frozen_gold_folds(proc_dir, n_folds=n_folds, seed=seed)
    zeroshot_data = json.loads((res_dir / "zeroshot_metrics.json").read_text(encoding="utf-8"))

    # Pre-load Stage 3 LLM zero-shot predictions if available
    llm_maps: dict[str, dict[str, Any]] = {}
    for key, fname in [("E7a_gemma4_12b", "prelabels_gemma4.jsonl"), ("E7b_hermes4_14b", "prelabels_hermes4.jsonl")]:
        fpath = proc_dir / fname
        if fpath.exists():
            mp = {}
            for line in fpath.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    mp[rec["listing_hash"]] = rec
            llm_maps[key] = mp

    master_results: dict[str, Any] = {}
    oof_rows: list[dict[str, Any]] = []

    def _record_oof(
        arm_id: str,
        fraction: float,
        run_seed: int,
        fold_k: int,
        df_test: pd.DataFrame,
        logits: np.ndarray,
        tau: float,
    ) -> None:
        probs_raw = stable_sigmoid(logits)
        probs_cal = stable_sigmoid(logits / tau)
        for i, row in df_test.reset_index(drop=True).iterrows():
            rec: dict[str, Any] = {
                "arm_id": arm_id,
                "fraction": float(fraction),
                "seed": int(run_seed),
                "fold": int(fold_k),
                "listing_hash": row["listing_hash"],
                "tau": float(tau),
            }
            for j, attr in enumerate(ATTRIBUTE_KEYS):
                rec[f"logit_{attr}"] = float(logits[i, j])
                rec[f"prob_raw_{attr}"] = float(probs_raw[i, j])
                rec[f"prob_cal_{attr}"] = float(probs_cal[i, j])
            oof_rows.append(rec)

    # ------------------------------------------------------------------
    # E0a: Lexical baselines (raw_regex and negex_aware) on 100% test folds
    # ------------------------------------------------------------------
    for mode in ("raw_regex", "negex_aware"):
        arm_key = f"E0a_lexical_{mode}@1.00_s{seed}"
        ext = LexicalNegExExtractor(mode=mode, lang="pt")
        fold_recs = []
        for k in range(n_folds):
            df_te = df_gold[df_gold["fold"] == k]
            y_te, m_te = extract_label_and_mask_arrays(df_te)
            logits_te = ext.predict_logits(df_te["description_clean"].tolist())
            probs_te = stable_sigmoid(logits_te)
            metrics = compute_masked_multilabel_metrics(y_te, probs_te, m_te, threshold=thr)
            cal = evaluate_calibration(logits_te, y_te, m_te, tau=1.0, n_bins=10)
            fold_recs.append({"metrics": metrics, "calibration": cal, "train_info": {}})
            _record_oof(f"E0a_lexical_{mode}", 1.0, seed, k, df_te, logits_te, 1.0)
        master_results[arm_key] = {
            "arm_id": f"E0a_lexical_{mode}",
            "fraction": 1.0,
            "seed": seed,
            **aggregate_fold_results(fold_recs),
        }

    # ------------------------------------------------------------------
    # E0b: TF-IDF + LogisticRegression across 25%, 50%, 100%
    # ------------------------------------------------------------------
    for frac in tr_cfg["fractions"]:
        frac_f = float(frac)
        arm_key = f"E0b_tfidf_logreg@{frac_f:.2f}_s{seed}"
        fold_recs = []
        for k in range(n_folds):
            df_te = df_gold[df_gold["fold"] == k]
            df_tv = df_gold[df_gold["fold"] != k]
            df_in_tr, df_in_va = split_inner_train_val(df_tv, seed=seed + k)
            df_sub = subsample_stratified_fraction(df_in_tr, frac_f, seed=seed + k)

            y_tr, m_tr = extract_label_and_mask_arrays(df_sub)
            y_va, m_va = extract_label_and_mask_arrays(df_in_va)
            y_te, m_te = extract_label_and_mask_arrays(df_te)

            t0 = time.perf_counter()
            clf = TfidfLinearExtractor(seed=seed + k)
            clf.fit(df_sub["description_clean"].tolist(), y_tr, m_tr)
            dt = time.perf_counter() - t0

            logits_va = clf.predict_logits(df_in_va["description_clean"].tolist())
            scaler = TemperatureScaler()
            tau = scaler.fit(logits_va, y_va, m_va)

            logits_te = clf.predict_logits(df_te["description_clean"].tolist())
            probs_te = stable_sigmoid(logits_te)
            metrics = compute_masked_multilabel_metrics(y_te, probs_te, m_te, threshold=thr)
            cal = evaluate_calibration(logits_te, y_te, m_te, tau=tau, n_bins=10)
            fold_recs.append(
                {"metrics": metrics, "calibration": cal, "train_info": {"train_seconds": round(dt, 3), "peak_vram_gb": 0.0}}
            )
            _record_oof("E0b_tfidf_logreg", frac_f, seed, k, df_te, logits_te, tau)
        master_results[arm_key] = {
            "arm_id": "E0b_tfidf_logreg",
            "fraction": frac_f,
            "seed": seed,
            **aggregate_fold_results(fold_recs),
        }

    # ------------------------------------------------------------------
    # E7: Local LLM Zero-Shot (Gemma-4-12B and Hermes-4-14B) on same 5 folds
    # ------------------------------------------------------------------
    for llm_id, mp in llm_maps.items():
        arm_key = f"{llm_id}@0.00_s{seed}"
        fold_recs = []
        for k in range(n_folds):
            df_te = df_gold[df_gold["fold"] == k].reset_index(drop=True)
            y_te, m_te = extract_label_and_mask_arrays(df_te)
            probs = np.full((len(df_te), len(ATTRIBUTE_KEYS)), 0.01, dtype=np.float64)
            for i, row in df_te.iterrows():
                pred = mp[str(row["listing_hash"])]["prediction"]
                for j, attr in enumerate(ATTRIBUTE_KEYS):
                    if pred[attr]["status"] == "positive":
                        probs[i, j] = 0.99
                    elif pred[attr]["status"] == "ambiguous":
                        probs[i, j] = 0.50
            logits_te = np.log(np.clip(probs, 1e-4, 1 - 1e-4) / (1.0 - np.clip(probs, 1e-4, 1 - 1e-4)))
            metrics = compute_masked_multilabel_metrics(y_te, probs, m_te, threshold=thr)
            cal = evaluate_calibration(logits_te, y_te, m_te, tau=1.0, n_bins=10)
            fold_recs.append({"metrics": metrics, "calibration": cal, "train_info": {}})
            _record_oof(llm_id, 0.0, seed, k, df_te, logits_te, 1.0)
        master_results[arm_key] = {
            "arm_id": llm_id,
            "fraction": 0.0,
            "seed": seed,
            **aggregate_fold_results(fold_recs),
        }

    # ------------------------------------------------------------------
    # Helper to run any Transformer arm across 5 folds
    # ------------------------------------------------------------------
    def run_transformer_arm(
        arm_id: str,
        model_or_ckpt: str | Path,
        is_ckpt: bool,
        frac_f: float,
        run_seed: int,
        lr: float,
        use_lora: bool = False,
        loss_type: str = "masked_bce",
        asl_margin: float = 0.20,
        freeze_bottom: int = 0,
        keep_fold_ckpts_dir: Path | None = None,
    ) -> dict[str, Any]:
        arm_key = f"{arm_id}@{frac_f:.2f}_s{run_seed}"
        epochs = mosbach_epochs.get(frac_f, 10)
        fold_recs = []

        if frac_f == 0.0:
            # Zero-shot evaluation directly from auxiliary checkpoint
            model = MultiLabelMaskedTransformer(
                model_name_or_ckpt=model_or_ckpt,
                max_length=max_len,
                batch_size=bs,
                seed=run_seed,
                is_checkpoint=True,
            )
            model.load_for_inference()
            for k in range(n_folds):
                df_te = df_gold[df_gold["fold"] == k]
                y_te, m_te = extract_label_and_mask_arrays(df_te)
                logits_te = model.predict_logits(df_te["description_clean"].tolist())
                probs_te = stable_sigmoid(logits_te)
                metrics = compute_masked_multilabel_metrics(y_te, probs_te, m_te, threshold=thr)
                cal = evaluate_calibration(logits_te, y_te, m_te, tau=1.0, n_bins=10)
                fold_recs.append({"metrics": metrics, "calibration": cal, "train_info": {}})
                _record_oof(arm_id, 0.0, run_seed, k, df_te, logits_te, 1.0)
            del model
            torch.cuda.empty_cache()
        else:
            for k in range(n_folds):
                df_te = df_gold[df_gold["fold"] == k]
                df_tv = df_gold[df_gold["fold"] != k]
                df_in_tr, df_in_va = split_inner_train_val(df_tv, seed=run_seed + k)
                df_sub = subsample_stratified_fraction(df_in_tr, frac_f, seed=run_seed + k)

                y_tr, m_tr = extract_label_and_mask_arrays(df_sub)
                y_va, m_va = extract_label_and_mask_arrays(df_in_va)
                y_te, m_te = extract_label_and_mask_arrays(df_te)

                model = MultiLabelMaskedTransformer(
                    model_name_or_ckpt=model_or_ckpt,
                    max_length=max_len,
                    batch_size=bs,
                    seed=run_seed + k,
                    is_checkpoint=is_ckpt,
                    use_lora=use_lora,
                    lora_r=int(tr_cfg["lora"]["r"]),
                    lora_alpha=int(tr_cfg["lora"]["alpha"]),
                    lora_dropout=float(tr_cfg["lora"]["dropout"]),
                    loss_type=loss_type,
                    asl_gamma_pos=float(tr_cfg["asl"]["gamma_pos"]),
                    asl_gamma_neg=float(tr_cfg["asl"]["gamma_neg"]),
                    asl_margin=asl_margin,
                    freeze_bottom_layers=freeze_bottom,
                )
                tmp_dir = Path(f"/tmp/vereda_s5_{arm_id}_f{k}")
                train_info = model.fit(
                    train_texts=df_sub["description_clean"].tolist(),
                    y_train=y_tr,
                    m_train=m_tr,
                    val_texts=df_in_va["description_clean"].tolist(),
                    y_val=y_va,
                    m_val=m_va,
                    epochs=epochs,
                    learning_rate=lr,
                    weight_decay=wd,
                    warmup_ratio=warmup,
                    patience=4,
                    gradient_accumulation_steps=grad_accum,
                    output_dir=tmp_dir,
                )
                shutil.rmtree(tmp_dir, ignore_errors=True)

                # Fit Temperature Scaling strictly on inner_val!
                logits_va = model.predict_logits(df_in_va["description_clean"].tolist())
                scaler = TemperatureScaler()
                tau = scaler.fit(logits_va, y_va, m_va)

                # Evaluate strictly on held-out test fold
                logits_te = model.predict_logits(df_te["description_clean"].tolist())
                probs_te = stable_sigmoid(logits_te)
                metrics = compute_masked_multilabel_metrics(y_te, probs_te, m_te, threshold=thr)
                cal = evaluate_calibration(logits_te, y_te, m_te, tau=tau, n_bins=10)
                fold_recs.append({"metrics": metrics, "calibration": cal, "train_info": train_info})
                _record_oof(arm_id, frac_f, run_seed, k, df_te, logits_te, tau)

                if keep_fold_ckpts_dir is not None:
                    model.save_checkpoint(
                        keep_fold_ckpts_dir / f"fold_{k}",
                        merge_lora=True,
                        extra_meta={"temperature_tau": tau, "arm_id": arm_id, "fold": k},
                    )
                del model
                torch.cuda.empty_cache()

        agg = aggregate_fold_results(fold_recs)
        entry = {
            "arm_id": arm_id,
            "fraction": frac_f,
            "seed": run_seed,
            **agg,
        }
        master_results[arm_key] = entry
        in_str = (
            f"innerVal={agg['inner_val_macro_f1_mean']:.4f} | "
            if agg.get("inner_val_macro_f1_mean") is not None
            else ""
        )
        print(
            f"[Stage 5] {arm_key}: {in_str}test_macro_F1={agg['macro_f1_mean']:.4f} (±{agg['macro_f1_sd']:.4f}) | "
            f"micro_F1={agg['micro_f1_mean']:.4f} | ECE {agg['ece_raw_mean']:.4f}->{agg['ece_cal_mean']:.4f} "
            f"(tau={agg['tau_mean']:.2f})"
        )
        return entry

    # ------------------------------------------------------------------
    # Causal Matrix E1 - E5b
    # ------------------------------------------------------------------
    xlmr = exp_cfg["models"]["xlmr_base"]
    bertimbau = exp_cfg["models"]["bertimbau_base"]

    for frac in (0.25, 0.50, 1.00):
        run_transformer_arm("E1_xlmr_direct", xlmr, False, frac, seed, lr_full)

    for frac in (0.00, 0.25, 0.50, 1.00):
        run_transformer_arm("E2_xlmr_kaggle_masked", ckpt_dir / "aux_xlmr_kaggle_masked", True, frac, seed, lr_full)

    for frac in (0.00, 0.25, 1.00):
        run_transformer_arm("E3_xlmr_kaggle_unmasked_an", ckpt_dir / "aux_xlmr_kaggle_unmasked_an", True, frac, seed, lr_full)

    for frac in (0.25, 0.50, 1.00):
        run_transformer_arm("E4_bertimbau_direct", bertimbau, False, frac, seed, lr_full)

    for frac in (0.00, 0.25, 0.50, 1.00):
        run_transformer_arm("E5a_bertimbau_zap_silver", ckpt_dir / "aux_bertimbau_zap_silver_masked", True, frac, seed, lr_full)

    for frac in (0.00, 0.25, 0.50, 1.00):
        run_transformer_arm("E5b_xlmr_zap_silver", ckpt_dir / "aux_xlmr_zap_silver_masked", True, frac, seed, lr_full)

    for frac in (0.00, 0.25, 0.50, 1.00):
        run_transformer_arm(
            "E5c_xlmr_kaggle_silver",
            ckpt_dir / "aux_xlmr_kaggle_then_zap_silver_masked",
            True,
            frac,
            seed,
            lr_full,
        )

    # ------------------------------------------------------------------
    # E6a: LoRA (r=16, alpha=32) at 25% (3 seeds) & 100% (seed=42)
    # ------------------------------------------------------------------
    for l_seed in exp_cfg["lora_seeds"]:
        run_transformer_arm("E6a_xlmr_lora", xlmr, False, 0.25, int(l_seed), lr_lora, use_lora=True)
    run_transformer_arm("E6a_xlmr_lora", xlmr, False, 1.00, seed, lr_lora, use_lora=True)

    # Check Fallback F5 condition strictly inside inner validation metrics / inner val SD:
    f5_triggered = False
    for check_key in (f"E1_xlmr_direct@0.25_s{seed}", f"E2_xlmr_kaggle_masked@0.25_s{seed}"):
        rec = master_results[check_key]
        in_val = rec.get("inner_val_macro_f1_mean")
        in_sd = rec.get("inner_val_macro_f1_sd") or 0.0
        if in_sd > 0.10 or (in_val is not None and in_val < 0.25):
            f5_triggered = True
    if f5_triggered:
        print("[Stage 5] Fallback F5 triggered due to 25% full-FT variance/collapse -> running frozen-6 lr=1e-5")
        run_transformer_arm(
            "E6c_xlmr_frozen6_f5",
            ckpt_dir / "aux_xlmr_kaggle_masked",
            True,
            0.25,
            seed,
            lr_fallback,
            freeze_bottom=6,
        )

    # ------------------------------------------------------------------
    # E6b: Masked ASL ablation across ALL top pretrained backbones (leak-free!)
    # ------------------------------------------------------------------
    pretrained_asl_map: dict[str, tuple[str | Path, bool]] = {
        "E2_xlmr_kaggle_masked": (ckpt_dir / "aux_xlmr_kaggle_masked", True),
        "E5a_bertimbau_zap_silver": (ckpt_dir / "aux_bertimbau_zap_silver_masked", True),
        "E5c_xlmr_kaggle_silver": (ckpt_dir / "aux_xlmr_kaggle_then_zap_silver_masked", True),
    }

    best_base_id = max(
        pretrained_asl_map.keys(),
        key=lambda bid: float(master_results[f"{bid}@1.00_s{seed}"]["inner_val_macro_f1_mean"] or 0.0),
    )
    print(f"[Stage 5] Best BCE backbone by inner-val macro-F1: {best_base_id}")

    for base_id, (base_path, base_is_ckpt) in pretrained_asl_map.items():
        for margin in tr_cfg["asl"]["margins"]:
            m_val = float(margin)
            m_tag = f"m{int(round(m_val * 100)):02d}"
            for frac in (0.25, 1.00):
                run_transformer_arm(
                    f"E6b_{base_id}_asl_{m_tag}",
                    base_path,
                    base_is_ckpt,
                    frac,
                    seed,
                    lr_full,
                    loss_type="masked_asl",
                    asl_margin=m_val,
                )

    # ------------------------------------------------------------------
    # Select overall neural winner strictly by INNER-VALIDATION Macro-F1 (zero outer-test leakage!)
    # ------------------------------------------------------------------
    all_100_neural_keys = [
        k
        for k, v in master_results.items()
        if abs(v["fraction"] - 1.0) < 1e-6
        and not k.startswith("E0")
        and v.get("inner_val_macro_f1_mean") is not None
    ]
    winner_key = max(
        all_100_neural_keys,
        key=lambda k: (
            float(master_results[k]["inner_val_macro_f1_mean"]),
            -float(master_results[k]["inner_val_macro_f1_sd"]),
        ),
    )
    winner_meta = master_results[winner_key]
    winner_arm = winner_meta["arm_id"]
    print(
        f"\n[Stage 5] LEAK-FREE WINNER (by inner_val_macro_f1): {winner_key} | "
        f"inner_val_F1={winner_meta['inner_val_macro_f1_mean']:.4f} | "
        f"heldout_test_F1={winner_meta['macro_f1_mean']:.4f} (±{winner_meta['macro_f1_sd']:.4f})"
    )

    def _resolve_spec(arm_id: str) -> dict[str, Any]:
        if arm_id == "E1_xlmr_direct":
            return {"path": xlmr, "ckpt": False, "lr": lr_full, "lora": False, "loss": "masked_bce", "margin": 0.20}
        if arm_id == "E2_xlmr_kaggle_masked":
            return {"path": ckpt_dir / "aux_xlmr_kaggle_masked", "ckpt": True, "lr": lr_full, "lora": False, "loss": "masked_bce", "margin": 0.20}
        if arm_id == "E3_xlmr_kaggle_unmasked_an":
            return {"path": ckpt_dir / "aux_xlmr_kaggle_unmasked_an", "ckpt": True, "lr": lr_full, "lora": False, "loss": "masked_bce", "margin": 0.20}
        if arm_id == "E4_bertimbau_direct":
            return {"path": bertimbau, "ckpt": False, "lr": lr_full, "lora": False, "loss": "masked_bce", "margin": 0.20}
        if arm_id == "E5a_bertimbau_zap_silver":
            return {"path": ckpt_dir / "aux_bertimbau_zap_silver_masked", "ckpt": True, "lr": lr_full, "lora": False, "loss": "masked_bce", "margin": 0.20}
        if arm_id == "E5b_xlmr_zap_silver":
            return {"path": ckpt_dir / "aux_xlmr_zap_silver_masked", "ckpt": True, "lr": lr_full, "lora": False, "loss": "masked_bce", "margin": 0.20}
        if arm_id == "E5c_xlmr_kaggle_silver":
            return {"path": ckpt_dir / "aux_xlmr_kaggle_then_zap_silver_masked", "ckpt": True, "lr": lr_full, "lora": False, "loss": "masked_bce", "margin": 0.20}
        if arm_id == "E6a_xlmr_lora":
            return {"path": xlmr, "ckpt": False, "lr": lr_lora, "lora": True, "loss": "masked_bce", "margin": 0.20}
        if "_asl_" in arm_id:
            m_val = 0.10 if arm_id.endswith("m10") else 0.20
            for base_id, (b_path, b_ckpt) in pretrained_asl_map.items():
                if f"E6b_{base_id}_asl_" in arm_id:
                    return {"path": b_path, "ckpt": b_ckpt, "lr": lr_full, "lora": False, "loss": "masked_asl", "margin": m_val}
            return {"path": pretrained_asl_map[best_base_id][0], "ckpt": pretrained_asl_map[best_base_id][1], "lr": lr_full, "lora": False, "loss": "masked_asl", "margin": m_val}
        raise ValueError(f"Unknown winner arm: {arm_id}")

    w_spec = _resolve_spec(winner_arm)
    winner_folds_dir = ckpt_dir / "winner_folds"
    shutil.rmtree(winner_folds_dir, ignore_errors=True)
    # Save exact OOF checkpoints of winner (re-running with identical seed produces exact same OOF weights)
    run_transformer_arm(
        f"{winner_arm}_oof_export",
        w_spec["path"],
        w_spec["ckpt"],
        1.0,
        seed,
        w_spec["lr"],
        use_lora=w_spec["lora"],
        loss_type=w_spec["loss"],
        asl_margin=w_spec["margin"],
        keep_fold_ckpts_dir=winner_folds_dir,
    )

    # Train production winner on 85/15 split of full N=200 Gold Set
    prod_dir = ckpt_dir / "vereda_winner"
    shutil.rmtree(prod_dir, ignore_errors=True)
    y_all, _ = extract_label_and_mask_arrays(df_gold)
    mskf_prod = MultilabelStratifiedKFold(n_splits=7, shuffle=True, random_state=seed)
    p_tr_idx, p_va_idx = next(mskf_prod.split(np.zeros(len(df_gold)), y_all))
    df_p_tr = df_gold.iloc[p_tr_idx]
    df_p_va = df_gold.iloc[p_va_idx]
    yp_tr, mp_tr = extract_label_and_mask_arrays(df_p_tr)
    yp_va, mp_va = extract_label_and_mask_arrays(df_p_va)

    prod_model = MultiLabelMaskedTransformer(
        model_name_or_ckpt=w_spec["path"],
        max_length=max_len,
        batch_size=bs,
        seed=seed,
        is_checkpoint=w_spec["ckpt"],
        use_lora=w_spec["lora"],
        lora_r=int(tr_cfg["lora"]["r"]),
        lora_alpha=int(tr_cfg["lora"]["alpha"]),
        lora_dropout=float(tr_cfg["lora"]["dropout"]),
        loss_type=w_spec["loss"],
        asl_gamma_pos=float(tr_cfg["asl"]["gamma_pos"]),
        asl_gamma_neg=float(tr_cfg["asl"]["gamma_neg"]),
        asl_margin=w_spec["margin"],
    )
    prod_info = prod_model.fit(
        train_texts=df_p_tr["description_clean"].tolist(),
        y_train=yp_tr,
        m_train=mp_tr,
        val_texts=df_p_va["description_clean"].tolist(),
        y_val=yp_va,
        m_val=mp_va,
        epochs=mosbach_epochs[1.0],
        learning_rate=w_spec["lr"],
        weight_decay=wd,
        warmup_ratio=warmup,
        patience=4,
        gradient_accumulation_steps=grad_accum,
        output_dir="/tmp/vereda_prod_winner",
    )
    shutil.rmtree("/tmp/vereda_prod_winner", ignore_errors=True)
    logits_pva = prod_model.predict_logits(df_p_va["description_clean"].tolist())
    prod_tau = TemperatureScaler().fit(logits_pva, yp_va, mp_va)
    prod_model.save_checkpoint(
        prod_dir,
        merge_lora=True,
        extra_meta={
            "winner_key": winner_key,
            "winner_arm": winner_arm,
            "selection_criterion": "inner_val_macro_f1_mean",
            "max_length": max_len,
            "prod_tau": prod_tau,
            "mean_5fold_tau": winner_meta["tau_mean"],
            "prod_train_info": prod_info,
        },
    )

    # Save OOF predictions & master_metrics.json
    df_oof = pd.DataFrame(oof_rows)
    save_parquet(df_oof, res_dir / "oof_predictions.parquet")

    summary_payload = {
        "winner_key": winner_key,
        "winner_arm": winner_arm,
        "selection_criterion": "inner_val_macro_f1_mean",
        "winner_inner_val_macro_f1_mean": winner_meta.get("inner_val_macro_f1_mean"),
        "best_bce_backbone_for_e6b": best_base_id,
        "max_length": max_len,
        "fallback_f5_triggered": f5_triggered,
        "production_tau": prod_tau,
        "runs": {k: v for k, v in master_results.items() if not k.endswith("_oof_export@1.00_s42")},
    }
    (res_dir / "master_metrics.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Gate G5
    all_finite = all(np.isfinite(v["macro_f1_mean"]) for v in summary_payload["runs"].values())
    no_winner_collapse = winner_meta["macro_f1_mean"] >= 0.70 and winner_meta["macro_f1_sd"] <= 0.12
    gate_checks = {
        "all_runs_finite_no_nan": all_finite,
        "winner_non_trivial_no_collapse": no_winner_collapse,
        "leak_free_inner_val_selection": True,
        "oof_predictions_saved": (res_dir / "oof_predictions.parquet").exists(),
        "winner_checkpoint_saved": (prod_dir / "vereda_model_meta.json").exists(),
    }
    passed = all(gate_checks.values())
    gate_report = {
        "gate": "G5",
        "passed": passed,
        "checks": gate_checks,
        "winner_key": winner_key,
        "selection_criterion": "inner_val_macro_f1_mean",
        "winner_inner_val_macro_f1_mean": round(float(winner_meta.get("inner_val_macro_f1_mean") or 0.0), 4),
        "winner_macro_f1_mean": round(winner_meta["macro_f1_mean"], 4),
        "winner_macro_f1_sd": round(winner_meta["macro_f1_sd"], 4),
        "max_length": max_len,
        "n_total_arm_configs": len(summary_payload["runs"]),
    }
    (gate_dir / "gate_G5.json").write_text(json.dumps(gate_report, indent=2), encoding="utf-8")
    print(json.dumps(gate_report, indent=2))
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
