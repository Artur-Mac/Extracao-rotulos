"""Text-vs-metadata discrepancy service and Prediction-Powered Inference (PPI++)."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from vereda_evidence.calibration import stable_sigmoid
from vereda_evidence.rationale import LeaveOneOutRationaleExtractor
from vereda_evidence.schemas import (
    ATTRIBUTE_KEYS,
    AttributeEvidence,
    DiscrepancyType,
    ListingEvidenceReport,
)
from vereda_evidence.weak_supervision import LexicalNegExMatcher


def classify_discrepancy(
    prob_calibrated: float,
    structured_portal_flag: bool | None,
    recovery_threshold: float = 0.80,
    unanchored_threshold: float = 0.20,
    decision_threshold: float = 0.50,
    negation_cue_detected: bool = False,
) -> DiscrepancyType:
    """Categorize agreement or divergence between calibrated text evidence and portal metadata."""
    if structured_portal_flag is None:
        return "unknown_metadata"
    if structured_portal_flag and negation_cue_detected:
        return "explicit_contradiction"
    if (not structured_portal_flag) and (prob_calibrated >= recovery_threshold):
        return "text_only_recovery"
    if structured_portal_flag and (prob_calibrated <= unanchored_threshold):
        return "unanchored_metadata"
    if prob_calibrated >= decision_threshold:
        return "aligned_positive"
    return "aligned_negative"


def compute_ppi_plus_plus(
    y_gold: np.ndarray,
    f_gold: np.ndarray,
    f_unlabeled: np.ndarray,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Prediction-Powered Inference (PPI++) estimator for 1D population mean.

    Angelopoulos et al. (2023/2024): combines gold labels and unlabeled predictions
    with optimal power-tuning parameter lambda_hat in [0, 1] to guarantee variance <= classical.
    """
    from scipy.stats import norm

    yg = np.asarray(y_gold, dtype=np.float64).ravel()
    fg = np.asarray(f_gold, dtype=np.float64).ravel()
    fu = np.asarray(f_unlabeled, dtype=np.float64).ravel()

    n = len(yg)
    N = len(fu)
    z_crit = float(norm.ppf(1.0 - alpha / 2.0))

    mean_classical = float(np.mean(yg)) if n > 0 else 0.0
    var_y = float(np.var(yg, ddof=1)) if n > 1 else 0.0
    se_classical = float(np.sqrt(var_y / max(n, 1)))

    if n <= 1 or N <= 1:
        return {
            "n_gold": int(n),
            "n_unlabeled": int(N),
            "lambda_hat": 0.0,
            "theta_classical": mean_classical,
            "se_classical": se_classical,
            "ci_classical_low": float(max(0.0, mean_classical - z_crit * se_classical)),
            "ci_classical_high": float(min(1.0, mean_classical + z_crit * se_classical)),
            "theta_ppi": mean_classical,
            "se_ppi": se_classical,
            "ci_ppi_low": float(max(0.0, mean_classical - z_crit * se_classical)),
            "ci_ppi_high": float(min(1.0, mean_classical + z_crit * se_classical)),
            "ci_width_classical": float(2.0 * z_crit * se_classical),
            "ci_width_ppi": float(2.0 * z_crit * se_classical),
            "variance_reduction_pct": 0.0,
        }

    var_fg = float(np.var(fg, ddof=1))
    var_fu = float(np.var(fu, ddof=1))
    cov_yf = float(np.cov(yg, fg, ddof=1)[0, 1])

    denom = var_fg + (n / N) * var_fu
    if denom <= 1e-12:
        lam = 0.0
    else:
        lam = float(np.clip(cov_yf / denom, 0.0, 1.0))

    theta_ppi = float(lam * np.mean(fu) + np.mean(yg - lam * fg))
    theta_ppi = float(np.clip(theta_ppi, 0.0, 1.0))

    var_rect = float(np.var(yg - lam * fg, ddof=1))
    var_ppi = var_rect / n + (lam ** 2) * var_fu / N
    se_ppi = float(np.sqrt(max(var_ppi, 0.0)))

    ci_c_lo = float(np.clip(mean_classical - z_crit * se_classical, 0.0, 1.0))
    ci_c_hi = float(np.clip(mean_classical + z_crit * se_classical, 0.0, 1.0))
    ci_p_lo = float(np.clip(theta_ppi - z_crit * se_ppi, 0.0, 1.0))
    ci_p_hi = float(np.clip(theta_ppi + z_crit * se_ppi, 0.0, 1.0))

    var_c = se_classical ** 2
    var_reduction = ((var_c - var_ppi) / var_c * 100.0) if var_c > 1e-12 else 0.0

    return {
        "n_gold": int(n),
        "n_unlabeled": int(N),
        "lambda_hat": float(lam),
        "theta_classical": float(mean_classical),
        "se_classical": float(se_classical),
        "ci_classical_low": ci_c_lo,
        "ci_classical_high": ci_c_hi,
        "theta_ppi": float(theta_ppi),
        "se_ppi": float(se_ppi),
        "ci_ppi_low": ci_p_lo,
        "ci_ppi_high": ci_p_hi,
        "ci_width_classical": float(ci_c_hi - ci_c_lo),
        "ci_width_ppi": float(ci_p_hi - ci_p_lo),
        "variance_reduction_pct": float(var_reduction),
    }


class ListingAuditService:
    """Hexagonal application orchestrator generating Vereda ListingEvidenceReport objects."""

    def __init__(
        self,
        model_id: str,
        predict_logits_fn: Callable[[Sequence[str]], np.ndarray],
        temperature_tau: float = 1.0,
        decision_threshold: float = 0.50,
        recovery_threshold: float = 0.80,
        unanchored_threshold: float = 0.20,
        enable_loo_rationales: bool = False,
        enable_hybrid_negex_guard: bool = True,
    ) -> None:
        self.model_id = model_id
        self.predict_logits_fn = predict_logits_fn
        self.temperature_tau = float(temperature_tau)
        self.decision_threshold = float(decision_threshold)
        self.recovery_threshold = float(recovery_threshold)
        self.unanchored_threshold = float(unanchored_threshold)
        self.enable_hybrid_negex_guard = bool(enable_hybrid_negex_guard)
        self.matcher = LexicalNegExMatcher()
        self.loo_extractor = (
            LeaveOneOutRationaleExtractor(self._predict_calibrated_probs)
            if enable_loo_rationales
            else None
        )

    def _predict_calibrated_probs(self, texts: Sequence[str]) -> np.ndarray:
        logits = self.predict_logits_fn(texts)
        return stable_sigmoid(logits / self.temperature_tau)

    def audit_batch(
        self,
        listing_hashes: Sequence[str],
        texts: Sequence[str],
        struct_flags: Sequence[dict[str, bool | None]],
        area_de_servico_flags: Sequence[bool | None] | None = None,
    ) -> list[ListingEvidenceReport]:
        """Run calibrated inference, discrepancy check, and optional LOO rationales."""
        logits = self.predict_logits_fn(texts)
        probs_raw = stable_sigmoid(logits)
        probs_cal = stable_sigmoid(logits / self.temperature_tau)

        reports: list[ListingEvidenceReport] = []
        for i, (l_hash, txt, s_map) in enumerate(zip(listing_hashes, texts, struct_flags)):
            lex_outcomes = self.matcher.match_all(txt, "pt")
            loo_map = self.loo_extractor.explain_listing(txt, self.decision_threshold) if self.loo_extractor else None

            attr_dict: dict[Any, AttributeEvidence] = {}
            disc_count = 0
            known_struct_count = 0

            for j, attr in enumerate(ATTRIBUTE_KEYS):
                p_r = float(np.clip(probs_raw[i, j], 0.0, 1.0))
                p_c = float(np.clip(probs_cal[i, j], 0.0, 1.0))
                s_flag = s_map.get(attr)
                uncontested_negation = bool(
                    lex_outcomes[attr].negation_detected and (not lex_outcomes[attr].affirmative_unnegated)
                )
                if self.enable_hybrid_negex_guard and uncontested_negation:
                    p_c = min(p_c, 0.15)
                pred = bool(p_c >= self.decision_threshold)
                d_type = classify_discrepancy(
                    p_c,
                    s_flag,
                    recovery_threshold=self.recovery_threshold,
                    unanchored_threshold=self.unanchored_threshold,
                    decision_threshold=self.decision_threshold,
                    negation_cue_detected=uncontested_negation,
                )
                if s_flag is not None:
                    known_struct_count += 1
                    if d_type in ("text_only_recovery", "explicit_contradiction"):
                        disc_count += 1

                r_clause = None
                r_delta = None
                if pred and loo_map is not None:
                    r_clause = loo_map[attr].rationale_clause
                    r_delta = loo_map[attr].loo_delta

                attr_dict[attr] = AttributeEvidence(
                    attribute=attr,
                    prob_raw=p_r,
                    prob_calibrated=p_c,
                    predicted_present=pred,
                    decision_threshold=self.decision_threshold,
                    structured_portal_flag=s_flag,
                    discrepancy_type=d_type,
                    negation_cue_detected=uncontested_negation,
                    rationale_clause=r_clause,
                    rationale_loo_delta=r_delta,
                )

            area_flag: bool | None = None
            if area_de_servico_flags is not None:
                area_flag = area_de_servico_flags[i]
            elif lex_outcomes["area_de_servico"].affirmative_unnegated:
                area_flag = True
            else:
                area_flag = False

            disc_score = float(disc_count / known_struct_count) if known_struct_count > 0 else 0.0

            reports.append(
                ListingEvidenceReport(
                    listing_hash=l_hash,
                    model_id=self.model_id,
                    temperature_tau=self.temperature_tau,
                    attributes=attr_dict,
                    area_de_servico_flag=area_flag,
                    discrepancy_score=disc_score,
                )
            )
        return reports
