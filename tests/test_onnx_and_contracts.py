"""Tests for ListingAuditService, DuckDB/Parquet persistence, and ONNX runtime export."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pytest

from vereda_evidence.discrepancy import ListingAuditService
from vereda_evidence.export_onnx import export_and_benchmark_onnx
from vereda_evidence.storage import save_reports_to_duckdb_and_parquet


def test_audit_service_and_duckdb_persistence(tmp_path: Path) -> None:
    def mock_logits(texts):
        out = np.full((len(texts), 6), -3.0, dtype=np.float64)
        for i, t in enumerate(texts):
            if "elevador" in t.lower():
                out[i, 0] = 3.0
        return out

    svc = ListingAuditService(
        model_id="mock_v1",
        predict_logits_fn=mock_logits,
        temperature_tau=1.0,
        enable_loo_rationales=True,
    )
    reports = svc.audit_batch(
        listing_hashes=["h1"],
        texts=["Prédio moderno. Com elevador social. Sem vaga."],
        struct_flags=[
            {
                "elevador": False,
                "aceita_animais": True,
                "vaga_garagem": True,
                "mobiliado": False,
                "portaria_acesso": False,
                "lavanderia": False,
            }
        ],
    )
    assert len(reports) == 1
    rep = reports[0]
    assert rep.attributes["elevador"].discrepancy_type == "text_only_recovery"
    assert rep.attributes["aceita_animais"].discrepancy_type == "unanchored_metadata"
    assert rep.attributes["vaga_garagem"].discrepancy_type == "explicit_contradiction"
    assert "elevador" in (rep.attributes["elevador"].rationale_clause or "").lower()

    db_file, pq_file = save_reports_to_duckdb_and_parquet(
        reports,
        duckdb_path=tmp_path / "audit.duckdb",
        parquet_path=tmp_path / "audit.parquet",
    )
    assert db_file.exists() and pq_file is not None and pq_file.exists()
    with duckdb.connect(str(db_file)) as con:
        rows = con.execute("SELECT elevador_discrepancy_type FROM listing_evidence_reports").fetchall()
    assert rows == [("text_only_recovery",)]


def test_onnx_export_if_winner_checkpoint_exists(tmp_path: Path) -> None:
    ckpt = Path(__file__).resolve().parents[1] / "artifacts" / "checkpoints" / "vereda_winner"
    if not (ckpt / "vereda_model_meta.json").exists():
        pytest.skip("Winner checkpoint not trained yet")

    bench = export_and_benchmark_onnx(
        checkpoint_dir=ckpt,
        output_dir=tmp_path / "onnx_test",
        sample_texts=[
            "Apartamento em Boa Viagem com elevador social, 2 vagas cobertas e portaria 24 horas.",
            "Studio mobiliado na Várzea com lavanderia compartilhada, não aceita animais.",
        ],
        max_length=128,
        temperature_tau=1.0,
    )
    assert bench["max_prob_diff_fp32_vs_pytorch"] < 1e-3
    assert bench["int8_within_tolerance"] or bench["fallback_f6_triggered"]


def test_hybrid_negex_guard_consistency_and_dual_price_handling() -> None:
    def mock_high_mobiliado_logits(texts):
        out = np.full((len(texts), 6), -3.0, dtype=np.float64)
        for i in range(len(texts)):
            out[i, 3] = 3.0  # mobiliado strong neural logit
        return out

    svc = ListingAuditService(
        model_id="mock_hybrid",
        predict_logits_fn=mock_high_mobiliado_logits,
        temperature_tau=1.0,
        enable_loo_rationales=True,
        enable_hybrid_negex_guard=True,
    )
    base_struct = {
        "elevador": False,
        "aceita_animais": False,
        "vaga_garagem": False,
        "mobiliado": True,
        "portaria_acesso": False,
        "lavanderia": False,
    }
    reports = svc.audit_batch(
        listing_hashes=["h_neg", "h_dual"],
        texts=[
            "Apartamento excelente. NÃO MOBILIADO - APENAS COM OS MÓVEIS FIXOS.",
            "Apartamento ótimo.\nValor mobiliado: R$ 540.000\nValor sem mobília: R$ 518.000",
        ],
        struct_flags=[base_struct, base_struct],
    )
    assert len(reports) == 2

    neg_mob = reports[0].attributes["mobiliado"]
    assert neg_mob.prob_calibrated <= 0.15
    assert neg_mob.predicted_present is False
    assert neg_mob.negation_cue_detected is True
    assert neg_mob.discrepancy_type == "explicit_contradiction"
    assert neg_mob.rationale_clause is None

    dual_mob = reports[1].attributes["mobiliado"]
    assert dual_mob.prob_calibrated > 0.90
    assert dual_mob.predicted_present is True
    assert dual_mob.negation_cue_detected is False
    assert dual_mob.discrepancy_type == "aligned_positive"
