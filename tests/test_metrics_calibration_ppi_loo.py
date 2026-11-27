"""Tests for Temperature Scaling, ECE, Gwet AC1, LOO ERASER, and PPI++."""

from __future__ import annotations

import numpy as np

from vereda_evidence.calibration import TemperatureScaler, compute_ece_and_bins, stable_sigmoid
from vereda_evidence.discrepancy import compute_ppi_plus_plus
from vereda_evidence.metrics import compute_binary_agreement
from vereda_evidence.rationale import LeaveOneOutRationaleExtractor, segment_clauses_pt


def test_gwet_ac1_prevalence_paradox() -> None:
    # 95% raw agreement at 5% prevalence (200 items: 190 agree, 10 disagree)
    rng = np.random.RandomState(7)
    a = np.zeros(200, dtype=int)
    a[:10] = 1
    b = a.copy()
    # Flip 5 positives and 5 negatives -> 10 disagreements -> Po = 0.95, marginal p=0.05
    b[:5] = 0
    b[10:15] = 1
    stats = compute_binary_agreement(a, b)
    assert abs(stats["po"] - 0.95) < 1e-6
    assert stats["kappa"] < 0.55  # Kappa drops due to prevalence paradox
    assert stats["gwet_ac1"] > 0.90  # Gwet's AC1 remains stable


def test_temperature_scaling_reduces_overconfident_ece() -> None:
    rng = np.random.RandomState(42)
    true_logits = rng.normal(0.0, 1.5, size=(400, 6))
    y = rng.binomial(1, stable_sigmoid(true_logits)).astype(float)
    # Deliberately overconfident logits (4x temperature inflation)
    raw_logits = true_logits * 4.0
    mask = np.ones_like(y)

    ece_before, _ = compute_ece_and_bins(stable_sigmoid(raw_logits), y, mask)
    scaler = TemperatureScaler()
    tau = scaler.fit(raw_logits, y, mask)
    probs_after = scaler.transform_probs(raw_logits)
    ece_after, _ = compute_ece_and_bins(probs_after, y, mask)
    assert tau > 2.5
    assert ece_after < ece_before


def test_loo_rationale_extraction_and_ppi_variance_reduction() -> None:
    clauses = segment_clauses_pt("Apartamento amplo. O edifício possui elevador social. Perto da praia.")
    assert len(clauses) == 3

    def mock_predict(texts):
        out = np.full((len(texts), 6), 0.05, dtype=np.float64)
        for i, t in enumerate(texts):
            if "elevador" in t.lower():
                out[i, 0] = 0.92
        return out

    ext = LeaveOneOutRationaleExtractor(mock_predict)
    res = ext.explain_listing("Apartamento amplo. O edifício possui elevador social. Perto da praia.")
    assert res["elevador"].rationale_clause is not None
    assert "elevador" in res["elevador"].rationale_clause.lower()
    assert res["elevador"].comprehensiveness > 0.80
    assert abs(res["elevador"].sufficiency) < 0.05

    # PPI++ test: correlated predictor reduces CI width substantially over Gold-only
    rng = np.random.RandomState(123)
    y_g = rng.binomial(1, 0.35, size=200).astype(float)
    f_g = np.where(rng.rand(200) < 0.92, y_g, 1.0 - y_g)
    y_u_latent = rng.binomial(1, 0.35, size=1500).astype(float)
    f_u = np.where(rng.rand(1500) < 0.92, y_u_latent, 1.0 - y_u_latent)

    ppi = compute_ppi_plus_plus(y_g, f_g, f_u)
    assert 0.5 < ppi["lambda_hat"] <= 1.0
    assert ppi["se_ppi"] < ppi["se_classical"]
    assert ppi["ci_width_ppi"] < ppi["ci_width_classical"]
    assert ppi["variance_reduction_pct"] > 30.0
