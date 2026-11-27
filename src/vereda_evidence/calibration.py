"""Post-hoc Temperature Scaling, ECE, Brier Score, and reliability curve binning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def stable_sigmoid(logits: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid over numpy arrays."""
    return expit(logits)


@dataclass
class TemperatureScaler:
    """Single-scalar post-hoc Temperature Scaling fit on inner validation logits."""

    temperature: float = 1.0

    def fit(
        self,
        logits: np.ndarray,
        y_true: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> float:
        """Fit tau > 0 minimizing masked binary cross-entropy NLL."""
        logits = np.asarray(logits, dtype=np.float64)
        y_true = np.asarray(y_true, dtype=np.float64)
        if mask is None:
            valid = np.ones_like(y_true, dtype=bool)
        else:
            valid = np.asarray(mask, dtype=bool)

        z = logits[valid]
        y = y_true[valid]
        if z.size == 0:
            self.temperature = 1.0
            return self.temperature

        def nll_fn(log_tau_arr: np.ndarray) -> float:
            tau = float(np.exp(np.clip(log_tau_arr[0], -3.0, 3.0)))
            scaled = z / tau
            # Stable softplus(scaled) - y * scaled
            loss = np.logaddexp(0.0, scaled) - y * scaled
            return float(np.mean(loss))

        res = minimize(
            nll_fn,
            x0=np.array([0.0], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(-2.5, 2.5)],
        )
        self.temperature = float(np.exp(np.clip(res.x[0], -2.5, 2.5)))
        return self.temperature

    def transform_probs(self, logits: np.ndarray) -> np.ndarray:
        """Apply fitted temperature scalar to raw logits and return probabilities."""
        return stable_sigmoid(np.asarray(logits, dtype=np.float64) / self.temperature)


def compute_ece_and_bins(
    probs: np.ndarray,
    y_true: np.ndarray,
    mask: np.ndarray | None = None,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, float | int]]]:
    """Compute Expected Calibration Error (ECE) and per-bin reliability data."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    valid = np.ones_like(y_true, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)

    p = probs[valid]
    y = y_true[valid]
    n_total = len(p)
    if n_total == 0:
        return 0.0, []

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: list[dict[str, float | int]] = []
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        if b == n_bins - 1:
            in_bin = (p >= lo) & (p <= hi)
        else:
            in_bin = (p >= lo) & (p < hi)
        count = int(in_bin.sum())
        if count > 0:
            conf = float(np.mean(p[in_bin]))
            acc = float(np.mean(y[in_bin]))
            ece += (count / n_total) * abs(acc - conf)
        else:
            conf = 0.5 * (lo + hi)
            acc = 0.0
        bins_out.append(
            {
                "bin_low": lo,
                "bin_high": hi,
                "count": count,
                "avg_confidence": float(conf),
                "empirical_accuracy": float(acc),
            }
        )
    return float(ece), bins_out


def compute_brier_score(
    probs: np.ndarray,
    y_true: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    """Compute masked Brier score (mean squared error of predicted probabilities)."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    valid = np.ones_like(y_true, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if not np.any(valid):
        return 0.0
    return float(np.mean((probs[valid] - y_true[valid]) ** 2))


def evaluate_calibration(
    logits: np.ndarray,
    y_true: np.ndarray,
    mask: np.ndarray | None = None,
    tau: float = 1.0,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Evaluate pre-scaling and post-scaling ECE and Brier Score."""
    probs_raw = stable_sigmoid(logits)
    probs_cal = stable_sigmoid(logits / tau)
    ece_raw, bins_raw = compute_ece_and_bins(probs_raw, y_true, mask, n_bins=n_bins)
    ece_cal, bins_cal = compute_ece_and_bins(probs_cal, y_true, mask, n_bins=n_bins)
    brier_raw = compute_brier_score(probs_raw, y_true, mask)
    brier_cal = compute_brier_score(probs_cal, y_true, mask)
    return {
        "temperature_tau": float(tau),
        "ece_raw": ece_raw,
        "ece_calibrated": ece_cal,
        "brier_raw": brier_raw,
        "brier_calibrated": brier_cal,
        "bins_raw": bins_raw,
        "bins_calibrated": bins_cal,
    }
