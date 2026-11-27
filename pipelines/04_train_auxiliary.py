"""Stage 4: Auxiliary pre-training (Kaggle Masked/Unmasked-AN + ZAP Silver XLM-R/BERTimbau) and Zero-Shot eval -> Gate G4."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

from vereda_evidence.calibration import evaluate_calibration
from vereda_evidence.config import get_project_root, load_experiments
from vereda_evidence.metrics import compute_masked_multilabel_metrics
from vereda_evidence.models.transformer import MultiLabelMaskedTransformer
from vereda_evidence.schemas import ATTRIBUTE_KEYS
from vereda_evidence.storage import extract_label_and_mask_arrays, save_parquet


def ensure_frozen_gold_folds(proc_dir: Path, n_folds: int = 5, seed: int = 42) -> pd.DataFrame:
    """Create deterministic 5-fold Iterative Stratification assignment over recife_gold.parquet."""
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


def eval_on_recife_gold_folds(
    model: MultiLabelMaskedTransformer,
    df_gold_folds: pd.DataFrame,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Evaluate a checkpoint zero-shot on full Gold Set and across its 5 frozen folds."""
    texts = df_gold_folds["description_clean"].tolist()
    y_true, m_true = extract_label_and_mask_arrays(df_gold_folds)
    logits = model.predict_logits(texts)
    probs = 1.0 / (1.0 + np.exp(-logits))

    overall = compute_masked_multilabel_metrics(y_true, probs, m_true, threshold=threshold)
    cal = evaluate_calibration(logits, y_true, m_true, tau=1.0, n_bins=10)

    fold_macros, fold_micros = [], []
    for f in sorted(df_gold_folds["fold"].unique()):
        sel = (df_gold_folds["fold"] == f).to_numpy()
        fm = compute_masked_multilabel_metrics(y_true[sel], probs[sel], m_true[sel], threshold=threshold)
        fold_macros.append(fm["macro_f1"])
        fold_micros.append(fm["micro_f1"])

    return {
        "overall": overall,
        "calibration_tau1": {
            "ece": cal["ece_raw"],
            "brier": cal["brier_raw"],
        },
        "fold_macro_f1_mean": float(np.mean(fold_macros)),
        "fold_macro_f1_sd": float(np.std(fold_macros, ddof=1)),
        "fold_micro_f1_mean": float(np.mean(fold_micros)),
        "fold_micro_f1_sd": float(np.std(fold_micros, ddof=1)),
        "fold_macro_f1s": [float(x) for x in fold_macros],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 auxiliary pre-training & zero-shot eval.")
    parser.add_argument("--force", action="store_true", help="Retrain all auxiliary checkpoints from scratch.")
    args = parser.parse_args()

    root = get_project_root()
    exp_cfg = load_experiments()
    proc_dir = root / "data" / "processed"
    ckpt_dir = root / "artifacts" / "checkpoints"
    res_dir = root / "artifacts" / "results"
    gate_dir = root / "artifacts" / "gates"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    gate_dir.mkdir(parents=True, exist_ok=True)

    tr_cfg = exp_cfg["training"]
    seed = int(exp_cfg["seed"])
    max_len = int(tr_cfg["max_length"])
    bs = int(tr_cfg["batch_size"])
    grad_accum = int(tr_cfg.get("gradient_accumulation_steps", 1))
    lr = float(tr_cfg["lr_full"])
    wd = float(tr_cfg["weight_decay"])
    warmup = float(tr_cfg["warmup_ratio"])
    thr = float(tr_cfg["decision_threshold"])

    df_kaggle = pd.read_parquet(proc_dir / "kaggle_clean.parquet")
    df_silver = pd.read_parquet(proc_dir / "zap_silver.parquet").reset_index(drop=True)
    df_gold_folds = ensure_frozen_gold_folds(proc_dir, n_folds=int(tr_cfg["n_folds"]), seed=seed)

    # Split Kaggle into train / val / test
    k_tr = df_kaggle[df_kaggle["split"] == "train"]
    k_va = df_kaggle[df_kaggle["split"] == "val"]
    k_te = df_kaggle[df_kaggle["split"] == "test"]
    yk_tr, mk_tr = extract_label_and_mask_arrays(k_tr)
    yk_va, mk_va = extract_label_and_mask_arrays(k_va)
    yk_te, mk_te = extract_label_and_mask_arrays(k_te)

    # Split ZAP Silver 85/15 using MultilabelStratifiedKFold for internal validation
    ys, ms = extract_label_and_mask_arrays(df_silver)
    mskf_silver = MultilabelStratifiedKFold(n_splits=7, shuffle=True, random_state=seed)
    s_tr_idx, s_va_idx = next(mskf_silver.split(np.zeros(len(df_silver)), ys))
    s_tr = df_silver.iloc[s_tr_idx]
    s_va = df_silver.iloc[s_va_idx]
    ys_tr, ms_tr = extract_label_and_mask_arrays(s_tr)
    ys_va, ms_va = extract_label_and_mask_arrays(s_va)

    aux_specs = [
        {
            "name": "aux_xlmr_kaggle_masked",
            "backbone": exp_cfg["models"]["xlmr_base"],
            "train_texts": k_tr["description_clean"].tolist(),
            "y_train": yk_tr,
            "m_train": mk_tr,
            "val_texts": k_va["description_clean"].tolist(),
            "y_val": yk_va,
            "m_val": mk_va,
            "epochs": int(tr_cfg["auxiliary_epochs_kaggle"]),
            "eval_kaggle_test": True,
        },
        {
            "name": "aux_xlmr_kaggle_unmasked_an",
            "backbone": exp_cfg["models"]["xlmr_base"],
            "train_texts": k_tr["description_clean"].tolist(),
            "y_train": yk_tr,
            "m_train": np.ones_like(mk_tr),  # Assume-Negative ablation!
            "val_texts": k_va["description_clean"].tolist(),
            "y_val": yk_va,
            "m_val": mk_va,
            "epochs": int(tr_cfg["auxiliary_epochs_kaggle"]),
            "eval_kaggle_test": True,
        },
        {
            "name": "aux_xlmr_zap_silver_masked",
            "backbone": exp_cfg["models"]["xlmr_base"],
            "train_texts": s_tr["description_clean"].tolist(),
            "y_train": ys_tr,
            "m_train": ms_tr,
            "val_texts": s_va["description_clean"].tolist(),
            "y_val": ys_va,
            "m_val": ms_va,
            "epochs": int(tr_cfg["auxiliary_epochs_silver"]),
            "eval_kaggle_test": False,
        },
        {
            "name": "aux_bertimbau_zap_silver_masked",
            "backbone": exp_cfg["models"]["bertimbau_base"],
            "is_checkpoint": False,
            "train_texts": s_tr["description_clean"].tolist(),
            "y_train": ys_tr,
            "m_train": ms_tr,
            "val_texts": s_va["description_clean"].tolist(),
            "y_val": ys_va,
            "m_val": ms_va,
            "epochs": int(tr_cfg["auxiliary_epochs_silver"]),
            "eval_kaggle_test": False,
        },
        {
            "name": "aux_xlmr_kaggle_then_zap_silver_masked",
            "backbone": str(ckpt_dir / "aux_xlmr_kaggle_masked"),
            "is_checkpoint": True,
            "train_texts": s_tr["description_clean"].tolist(),
            "y_train": ys_tr,
            "m_train": ms_tr,
            "val_texts": s_va["description_clean"].tolist(),
            "y_val": ys_va,
            "m_val": ms_va,
            "epochs": int(tr_cfg["auxiliary_epochs_silver"]),
            "eval_kaggle_test": False,
        },
    ]

    results: dict[str, Any] = {}
    for spec in aux_specs:
        name = spec["name"]
        out_ckpt = ckpt_dir / name
        print(f"\n[Stage 4] === {name} ({spec['backbone']}, max_len={max_len}, epochs={spec['epochs']}) ===")
        if (out_ckpt / "vereda_model_meta.json").exists() and not args.force:
            print(f"[Stage 4] Checkpoint {out_ckpt} already exists — loading for evaluation.")
            model = MultiLabelMaskedTransformer(
                model_name_or_ckpt=out_ckpt,
                max_length=max_len,
                batch_size=bs,
                seed=seed,
                is_checkpoint=True,
            )
            model.load_for_inference()
            train_info = json.loads((out_ckpt / "vereda_model_meta.json").read_text(encoding="utf-8")).get(
                "train_info", {}
            )
        else:
            if out_ckpt.exists():
                shutil.rmtree(out_ckpt, ignore_errors=True)
            tmp_stage_dir = Path(f"/tmp/vereda_stage4_{name}")
            shutil.rmtree(tmp_stage_dir, ignore_errors=True)
            model = MultiLabelMaskedTransformer(
                model_name_or_ckpt=spec["backbone"],
                max_length=max_len,
                batch_size=bs,
                seed=seed,
                is_checkpoint=bool(spec.get("is_checkpoint", False)),
                loss_type="masked_bce",
            )
            train_info = model.fit(
                train_texts=spec["train_texts"],
                y_train=spec["y_train"],
                m_train=spec["m_train"],
                val_texts=spec["val_texts"],
                y_val=spec["y_val"],
                m_val=spec["m_val"],
                epochs=spec["epochs"],
                learning_rate=lr,
                weight_decay=wd,
                warmup_ratio=warmup,
                patience=3,
                gradient_accumulation_steps=grad_accum,
                output_dir=tmp_stage_dir,
            )
            shutil.rmtree(tmp_stage_dir, ignore_errors=True)
            model.save_checkpoint(out_ckpt, extra_meta={"train_info": train_info, "aux_name": name, "max_length": max_len})

        entry: dict[str, Any] = {"train_info": train_info}
        if spec["eval_kaggle_test"]:
            kte_probs = model.predict_proba(k_te["description_clean"].tolist())
            entry["kaggle_test"] = compute_masked_multilabel_metrics(yk_te, kte_probs, mk_te, threshold=thr)
        else:
            sva_probs = model.predict_proba(s_va["description_clean"].tolist())
            entry["silver_val"] = compute_masked_multilabel_metrics(ys_va, sva_probs, ms_va, threshold=thr)

        entry["recife_zeroshot"] = eval_on_recife_gold_folds(model, df_gold_folds, threshold=thr)
        results[name] = entry
        print(
            f"[Stage 4] {name} -> Recife Zero-Shot macro-F1={entry['recife_zeroshot']['fold_macro_f1_mean']:.4f} "
            f"(±{entry['recife_zeroshot']['fold_macro_f1_sd']:.4f})"
        )

    (res_dir / "zeroshot_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    kaggle_masked_f1 = results["aux_xlmr_kaggle_masked"]["kaggle_test"]["macro_f1"]
    all_finite = all(
        np.isfinite(results[k]["recife_zeroshot"]["fold_macro_f1_mean"])
        for k in results
    )
    gate_checks = {
        "all_5_checkpoints_converged_finite": len(results) == 5 and all_finite,
        "kaggle_masked_test_macro_f1_ge_080": kaggle_masked_f1 >= 0.80,
    }
    passed = all(gate_checks.values())
    gate_report = {
        "gate": "G4",
        "passed": passed,
        "checks": gate_checks,
        "kaggle_masked_test_macro_f1": round(kaggle_masked_f1, 4),
        "kaggle_unmasked_an_test_macro_f1": round(
            results["aux_xlmr_kaggle_unmasked_an"]["kaggle_test"]["macro_f1"], 4
        ),
        "recife_zeroshot_macro_f1s": {
            k: round(results[k]["recife_zeroshot"]["fold_macro_f1_mean"], 4) for k in results
        },
    }
    (gate_dir / "gate_G4.json").write_text(json.dumps(gate_report, indent=2), encoding="utf-8")
    print(json.dumps(gate_report, indent=2))
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
