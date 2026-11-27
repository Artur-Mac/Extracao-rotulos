"""Sentence/clause segmentation and Leave-One-Out (LOO) ERASER rationale extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from vereda_evidence.schemas import ATTRIBUTE_KEYS

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\n+")
_CLAUSE_SPLIT_RE = re.compile(r",\s+|(?:\s+[-–•|]\s+)")


def segment_clauses_pt(text: str, max_clause_chars: int = 140) -> list[str]:
    """Split a PT-BR real estate description into readable sentences/clauses."""
    if not text or not text.strip():
        return []
    raw_sents = [s.strip() for s in _SENT_SPLIT_RE.split(text.strip()) if s and s.strip()]
    clauses: list[str] = []
    for sent in raw_sents:
        if len(sent) <= max_clause_chars:
            clauses.append(sent)
        else:
            sub = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sent) if c and c.strip()]
            if len(sub) > 1:
                clauses.extend(sub)
            else:
                clauses.append(sent)
    return [c for c in clauses if len(c) >= 3] or [text.strip()]


@dataclass
class RationaleResult:
    """LOO rationale and ERASER metrics for one (listing, attribute) pair."""

    attribute: str
    prob_full: float
    rationale_clause: str | None
    loo_delta: float
    comprehensiveness: float
    sufficiency: float


class LeaveOneOutRationaleExtractor:
    """Compute causal LOO sentence/clause rationales and ERASER Comprehensiveness/Sufficiency."""

    def __init__(self, predict_probs_fn: Callable[[Sequence[str]], np.ndarray]) -> None:
        self.predict_probs_fn = predict_probs_fn

    def explain_listing(
        self,
        text: str,
        decision_threshold: float = 0.5,
    ) -> dict[str, RationaleResult]:
        """Extract LOO rationales for all 6 attributes on a single listing."""
        clauses = segment_clauses_pt(text)
        if not clauses:
            return {
                attr: RationaleResult(attr, 0.0, None, 0.0, 0.0, 0.0)
                for attr in ATTRIBUTE_KEYS
            }

        batch_texts: list[str] = [text]
        occluded_texts: list[str] = []
        for idx in range(len(clauses)):
            remaining = [c for j, c in enumerate(clauses) if j != idx]
            occ = " ".join(remaining).strip() if remaining else " "
            occluded_texts.append(occ)
        batch_texts.extend(occluded_texts)
        batch_texts.extend(clauses)

        probs = self.predict_probs_fn(batch_texts)
        p_full = probs[0]
        p_occluded = probs[1 : 1 + len(clauses)]
        p_only = probs[1 + len(clauses) :]

        results: dict[str, RationaleResult] = {}
        for j, attr in enumerate(ATTRIBUTE_KEYS):
            p_base = float(p_full[j])
            deltas = p_base - p_occluded[:, j]
            best_idx = int(np.argmax(deltas))
            best_delta = float(deltas[best_idx])
            best_clause = clauses[best_idx]
            comp = best_delta
            suff = float(p_base - p_only[best_idx, j])

            results[attr] = RationaleResult(
                attribute=attr,
                prob_full=p_base,
                rationale_clause=best_clause if (p_base >= decision_threshold or best_delta > 0.02) else None,
                loo_delta=best_delta,
                comprehensiveness=comp,
                sufficiency=suff,
            )
        return results
