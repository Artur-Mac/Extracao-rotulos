"""Baseline E0a: Lexical matcher with optional NegEx negation scope guard."""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
from scipy.special import logit

from vereda_evidence.schemas import ATTRIBUTE_KEYS
from vereda_evidence.weak_supervision import LangCode, LexicalNegExMatcher


class LexicalNegExExtractor:
    """Deterministic lexical evidence extractor (raw_regex vs negex_aware)."""

    def __init__(
        self,
        mode: Literal["raw_regex", "negex_aware"] = "negex_aware",
        lang: LangCode = "pt",
        pos_prob: float = 0.99,
        neg_prob: float = 0.01,
    ) -> None:
        self.mode = mode
        self.lang = lang
        self.pos_prob = pos_prob
        self.neg_prob = neg_prob
        self.model_id = f"lexical_{mode}_{lang}"
        self.matcher = LexicalNegExMatcher()

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Return crisp confidence scores in {neg_prob, pos_prob} of shape (N, 6)."""
        out = np.full((len(texts), len(ATTRIBUTE_KEYS)), self.neg_prob, dtype=np.float64)
        for i, txt in enumerate(texts):
            outcomes = self.matcher.match_all(txt, self.lang)
            for j, attr in enumerate(ATTRIBUTE_KEYS):
                oc = outcomes[attr]
                if self.mode == "raw_regex":
                    hit = oc.raw_affirmative_hit
                else:
                    hit = oc.affirmative_unnegated and not oc.explicit_negative_hit
                if hit:
                    out[i, j] = self.pos_prob
        return out

    def predict_logits(self, texts: Sequence[str]) -> np.ndarray:
        """Convert probabilities to bounded log-odds."""
        probs = np.clip(self.predict_proba(texts), 1e-4, 1.0 - 1e-4)
        return logit(probs)
