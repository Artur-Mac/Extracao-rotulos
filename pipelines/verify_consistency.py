"""Automated consistency verifier preventing metric or denominator drift."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from vereda_evidence.calibration import compute_ece_and_bins
from vereda_evidence.config import get_project_root, load_taxonomy
from vereda_evidence.metrics import compute_masked_multilabel_metrics
from vereda_evidence.schemas import ATTRIBUTE_KEYS
from vereda_evidence.storage import extract_label_and_mask_arrays
from vereda_evidence.weak_supervision import LexicalNegExMatcher


def check_all_invariants(root: Path | None = None) -> list[str]:
    """Return a list of violation messages; empty list means 100% consistent."""
    root = root or get_project_root()
    proc_dir = root / "data" / "processed"
    res_dir = root / "artifacts" / "results"
    tab_dir = root / "artifacts" / "tables"

    errors: list[str] = []

    def _assert(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    # 1. Data & partition invariants
    df_cand = pd.read_parquet(proc_dir / "gold_candidates.parquet")
    df_gold = pd.read_parquet(proc_dir / "recife_gold_folds.parquet")
    df_silver = pd.read_parquet(proc_dir / "zap_silver.parquet")
    df_pool = pd.read_parquet(proc_dir / "recife_unlabeled_pool.parquet")
    df_oof = pd.read_parquet(res_dir / "oof_predictions.parquet")
    df_rep = pd.read_parquet(proc_dir / "vereda_audit_reports.parquet")

    _assert(len(df_cand) + len(df_silver) + len(df_pool) == 4003, "Partições iniciais não somam 4003.")
    _assert(len(df_gold) + len(df_silver) + len(df_pool) == 3943, "Partições finais não somam 3943.")
    g_h, s_h, p_h = set(df_gold["listing_hash"]), set(df_silver["listing_hash"]), set(df_pool["listing_hash"])
    _assert(len(g_h & s_h) == 0 and len(g_h & p_h) == 0 and len(s_h & p_h) == 0, "Colisão de hash entre partições finais.")

    # 2. Load consolidated metrics + companion JSONs
    summary = json.loads((res_dir / "verified_metrics_summary.json").read_text(encoding="utf-8"))
    master = json.loads((res_dir / "master_metrics.json").read_text(encoding="utf-8"))
    ctrl_ctx = json.loads((res_dir / "controlled_context_ablation_e5c.json").read_text(encoding="utf-8"))
    disc_ppi = json.loads((res_dir / "discrepancy_ppi.json").read_text(encoding="utf-8"))
    onnx_bench = json.loads((res_dir / "onnx_benchmark.json").read_text(encoding="utf-8"))

    # 3. Direct OOF recomputation checks (Pure E5c, Hybrid E5c+NegEx, Lexical+NegEx)
    tax_cfg = load_taxonomy()
    matcher = LexicalNegExMatcher(tax_cfg)

    def _merged(arm: str) -> pd.DataFrame:
        sub = df_oof[(df_oof["arm_id"] == arm) & np.isclose(df_oof["fraction"], 1.0) & (df_oof["seed"] == 42)].drop(columns=["fold"])
        return df_gold.merge(sub, on="listing_hash", how="inner")

    m_e5c = _merged("E5c_xlmr_kaggle_silver")
    m_lex = _merged("E0a_lexical_negex_aware")
    y_true, m_true = extract_label_and_mask_arrays(m_e5c)
    p_e5c = m_e5c[[f"prob_cal_{a}" for a in ATTRIBUTE_KEYS]].to_numpy(dtype=np.float64)
    p_lex = m_lex[[f"prob_cal_{a}" for a in ATTRIBUTE_KEYS]].to_numpy(dtype=np.float64)

    p_hyb = p_e5c.copy()
    for i, row in m_e5c.iterrows():
        out = matcher.match_all(str(row["description_clean"]), "pt")
        for j, attr in enumerate(ATTRIBUTE_KEYS):
            if out[attr].negation_detected and (not out[attr].affirmative_unnegated):
                p_hyb[i, j] = min(p_hyb[i, j], 0.15)

    met_e5c = compute_masked_multilabel_metrics(y_true, p_e5c, m_true, threshold=0.50)
    met_hyb = compute_masked_multilabel_metrics(y_true, p_hyb, m_true, threshold=0.50)
    met_lex = compute_masked_multilabel_metrics(y_true, p_lex, m_true, threshold=0.50)
    ece_e5c, _ = compute_ece_and_bins(p_e5c, y_true, m_true, n_bins=10)

    rec = summary["reconciled_metrics"]
    _assert(abs(met_e5c["macro_f1"] - rec["e5c_pure_neural_full_gold_N200"]["oof_macro_f1"]) < 2e-4, "Divergência OOF Macro-F1 E5c Puro.")
    _assert(abs(met_hyb["macro_f1"] - rec["e5c_hybrid_negex_full_gold_N200"]["oof_macro_f1"]) < 2e-4, "Divergência OOF Macro-F1 E5c Híbrido.")
    _assert(abs(met_lex["macro_f1"] - rec["lexical_negex_full_gold_N200"]["oof_macro_f1"]) < 2e-4, "Divergência OOF Macro-F1 Lexical+NegEx.")
    _assert(abs(ece_e5c - rec["e5c_pure_neural_full_gold_N200"]["oof_ece"]) < 2e-4, "Divergência ECE OOF E5c.")
    _assert(abs(master["runs"]["E5c_xlmr_kaggle_silver@1.00_s42"]["macro_f1_mean"] - rec["e5c_pure_neural_full_gold_N200"]["fold_macro_f1_mean"]) < 2e-4, "Divergência média por fold E5c.")

    # 4. Pool report counts vs JSONs
    tot_rec = sum(int((df_rep[f"{a}_discrepancy_type"] == "text_only_recovery").sum()) for a in ATTRIBUTE_KEYS)
    tot_un = sum(int((df_rep[f"{a}_discrepancy_type"] == "unanchored_metadata").sum()) for a in ATTRIBUTE_KEYS)
    tot_con = sum(int((df_rep[f"{a}_discrepancy_type"] == "explicit_contradiction").sum()) for a in ATTRIBUTE_KEYS)
    _assert(tot_rec == disc_ppi["pool_totals"]["text_only_recovery_cells"], "Pool text_only_recovery divergente.")
    _assert(tot_un == disc_ppi["pool_totals"]["unanchored_metadata_cells"], "Pool unanchored_metadata divergente.")
    _assert(tot_con == disc_ppi["pool_totals"]["explicit_contradiction_cells"], "Pool explicit_contradiction divergente.")
    _assert(tot_rec == summary["reconciliation_data_and_experiments"]["pool_audit_counts"]["total_recovery_cells"], "Resumo pool divergente.")

    # 5. PPI++ & ONNX methodological guardrails
    diag = disc_ppi.get("ppi_validity_diagnostics", {})
    _assert(disc_ppi.get("ppi_status") == "exploratory", "PPI++ deve estar classificado como exploratory.")
    _assert(diag.get("predictor_independent_of_gold_and_uniform") is True, "Preditor PPI++ precisa ser independente do Gold.")
    _assert(diag.get("identical_fixed_predictor_on_gold_and_pool") is True, "PPI++ requer f idêntico em Gold e Pool.")

    bc = onnx_bench.get("benchmark_conditions", {})
    _assert(bc.get("threads_intra_op") == 4 and bc.get("warmup_runs", 0) >= 5, "Benchmark CPU deve usar 4 threads e warmup >= 5.")
    _assert(bc.get("tokenization_included_in_model_ms") is False, "Benchmark CPU deve separar tokenização.")

    # 6. Controlled E5c 256 vs 512 sanity
    f100_c = ctrl_ctx["e5c_controlled_by_fraction"]["1.00"]
    _assert(abs(f100_c["e5c_512_fold_macro_mean"] - master["runs"]["E5c_xlmr_kaggle_silver@1.00_s42"]["macro_f1_mean"]) < 2e-4, "Ablação 512 divergente do master_metrics.")

    # 7. LaTeX table consistency checks (after Step 6 re-render)
    neg_stress = json.loads((res_dir / "negation_stress.json").read_text(encoding="utf-8"))
    st_sum = rec["e5c_pure_neural_stress_N140"]
    _assert(st_sum["n_stress_listings"] == neg_stress["n_stress_listings"], "N_stress divergente entre summary e negation_stress.json.")
    _assert(abs(st_sum["stress_macro_f1"] - neg_stress["models"]["E5c_xlmr_kaggle_silver@1.00"]["stress_macro_f1"]) < 2e-4, "Stress Macro-F1 divergente.")

    if tab_dir.exists() and (tab_dir / "tab_ablations.tex").exists():
        tab_ab = (tab_dir / "tab_ablations.tex").read_text(encoding="utf-8")
        _assert("N_{\\text{stress}}=140" in tab_ab and "N=200" in tab_ab, "tab_ablations.tex deve separar N_stress=140 e N=200.")

        tab_onnx = (tab_dir / "tab_onnx_cost.tex").read_text(encoding="utf-8")
        fp32_ms_str = f"{onnx_bench['onnx_fp32_cpu_ms_per_listing']:.1f}"
        pt_ms_str = f"{onnx_bench['pytorch_cpu_ms_per_listing']:.1f}"
        _assert(fp32_ms_str in tab_onnx and pt_ms_str in tab_onnx, f"tab_onnx_cost.tex não reflete latências equivalentes ({pt_ms_str} / {fp32_ms_str} ms).")

        tab_ppi = (tab_dir / "tab_discrepancy_ppi.tex").read_text(encoding="utf-8")
        el_ppi = disc_ppi["ppi_prevalence_exploratory_independent_f"]["elevador"]
        el_mean_str = f"{el_ppi['theta_ppi'] * 100:.1f}"
        _assert(el_mean_str in tab_ppi and "Exploratório" in tab_ppi, "tab_discrepancy_ppi.tex deve exibir PPI++ exploratório independente.")

    return errors


def main() -> None:
    errs = check_all_invariants()
    if errs:
        print("CONSISTENCY CHECK FAILED:")
        for e in errs:
            print("  -", e)
        sys.exit(1)
    print("ALL CONSISTENCY CHECKS PASSED (verified_metrics_summary.json, OOF, Pool, PPI++, ONNX, and LaTeX tables reconciled).")


if __name__ == "__main__":
    main()
