"""Targeted regression tests for masking, calibration, PPI++, and consolidated metric consistency."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch

from vereda_evidence.calibration import compute_ece_and_bins
from vereda_evidence.discrepancy import compute_ppi_plus_plus
from vereda_evidence.models.transformer import MaskedWeightedBCE


def test_masked_bce_loss_and_grad_invariant_to_masked_targets() -> None:
    loss_fn = MaskedWeightedBCE(pos_weight=torch.tensor([1.5, 2.0, 1.0, 3.0, 1.2, 2.5]))
    logits_a = torch.tensor([[1.4, -0.7, 0.5, -1.2, 0.8, 0.2], [-0.4, 1.1, -0.9, 2.1, -1.0, 0.6]], requires_grad=True)
    logits_b = logits_a.detach().clone().requires_grad_(True)
    mask = torch.tensor([[1.0, 0.0, 1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0, 1.0, 0.0]])

    y_a = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]])
    y_b = torch.tensor([[1.0, 1.0, 0.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0, 0.0, 1.0]])

    la = loss_fn(logits_a, y_a, mask)
    lb = loss_fn(logits_b, y_b, mask)
    assert torch.allclose(la, lb, atol=1e-7)

    la.backward()
    lb.backward()
    assert logits_a.grad is not None and logits_b.grad is not None
    assert torch.all(logits_a.grad[mask == 0.0] == 0.0)
    assert torch.allclose(logits_a.grad, logits_b.grad, atol=1e-7)


def test_ece_masks_ambiguous_and_matches_positive_frequency() -> None:
    # 4 active cells + 2 masked cells with maximally wrong probabilities
    probs = np.array([[0.20, 0.20, 0.90, 0.90, 0.99, 0.01]], dtype=np.float64)
    y = np.array([[0, 1, 1, 1, 0, 1]], dtype=np.int32)
    mask = np.array([[1, 1, 1, 1, 0, 0]], dtype=np.int32)

    ece, bins = compute_ece_and_bins(probs, y, mask, n_bins=10)
    # Bin [0.2, 0.3): n=2, avg_conf=0.20, pos_freq=0.50 -> gap=0.30
    # Bin [0.9, 1.0]: n=2, avg_conf=0.90, pos_freq=1.00 -> gap=0.10
    # Weighted ECE = (2/4)*0.30 + (2/4)*0.10 = 0.20
    assert abs(ece - 0.20) < 1e-6
    non_empty = [b for b in bins if b["count"] > 0]
    assert len(non_empty) == 2
    assert non_empty[0]["empirical_accuracy"] == 0.5
    assert non_empty[1]["empirical_accuracy"] == 1.0


def test_ppi_uncorrelated_predictor_falls_back_to_zero_lambda() -> None:
    rng = np.random.RandomState(99)
    y_g = np.array([0.0, 1.0] * 100)
    f_g = np.array([1.0, 0.0] * 100)  # Anti-correlated predictor -> Cov(Y, f) < 0
    f_u = rng.binomial(1, 0.5, size=1000).astype(float)

    res = compute_ppi_plus_plus(y_g, f_g, f_u)
    assert res["lambda_hat"] == 0.0
    assert abs(res["theta_ppi"] - res["theta_classical"]) < 1e-9
    assert abs(res["se_ppi"] - res["se_classical"]) < 1e-9


def test_verified_metrics_consistency_invariants() -> None:
    root = Path(__file__).resolve().parents[1]
    script = root / "pipelines" / "verify_consistency.py"
    spec = importlib.util.spec_from_file_location("verify_consistency", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    errs = mod.check_all_invariants(root)
    assert errs == [], f"Consistency invariant violations: {errs}"
