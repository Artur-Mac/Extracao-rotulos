"""Hexagonal Port protocol for interchangeable evidence extractors."""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np


class EvidenceExtractorProtocol(Protocol):
    """Unified inference contract implemented by Lexical, Linear, and Transformer models."""

    model_id: str

    def predict_logits(self, texts: Sequence[str]) -> np.ndarray:
        """Return raw log-odds of shape (N, 6)."""

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Return probabilities of shape (N, 6) in [0, 1]."""
