"""Lexical matching, NegEx negation guard, tri-state mask generation, and Cleanlab filtering."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
from cleanlab.filter import find_label_issues
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion

from vereda_evidence.config import load_taxonomy
from vereda_evidence.schemas import ATTRIBUTE_KEYS

LangCode = Literal["en", "pt"]


@dataclass(frozen=True)
class MatchOutcome:
    """Result of lexical + NegEx inspection for a single (text, attribute) pair."""

    raw_affirmative_hit: bool
    affirmative_unnegated: bool
    explicit_negative_hit: bool
    ambiguous_hit: bool
    negation_detected: bool
    matched_span: str | None


class LexicalNegExMatcher:
    """Clause-aware lexical matcher with 6-token pre/post NegEx scope guard."""

    def __init__(self, taxonomy: dict[str, Any] | None = None) -> None:
        self.taxonomy = taxonomy or load_taxonomy()
        neg_cfg = self.taxonomy["negex"]
        self.window_tokens = int(neg_cfg.get("window_tokens", 6))
        self.clause_breaker_re = re.compile(neg_cfg["clause_breakers_regex"], re.IGNORECASE)

        self._compiled: dict[str, dict[str, dict[str, list[re.Pattern[str]]]]] = {}
        for lang in ("en", "pt"):
            self._compiled[lang] = {}
            lang_lex = self.taxonomy["lexicons"][lang]
            for attr, spec in lang_lex.items():
                self._compiled[lang][attr] = {
                    "affirmative": [re.compile(p, re.IGNORECASE) for p in spec.get("affirmative", [])],
                    "negative_phrases": [re.compile(p, re.IGNORECASE) for p in spec.get("negative_phrases", [])],
                    "ambiguous": [re.compile(p, re.IGNORECASE) for p in spec.get("ambiguous", [])],
                }

        self._pre_neg: dict[str, list[re.Pattern[str]]] = {}
        self._post_neg: dict[str, list[re.Pattern[str]]] = {}
        for lang in ("en", "pt"):
            self._pre_neg[lang] = [
                re.compile(rf"\b{re.escape(tr)}\b", re.IGNORECASE)
                for tr in neg_cfg[lang]["pre_triggers"]
            ]
            self._post_neg[lang] = [
                re.compile(rf"\b{re.escape(tr)}\b", re.IGNORECASE)
                for tr in neg_cfg[lang]["post_triggers"]
            ]

    def _split_clauses(self, text: str) -> list[str]:
        if not text:
            return []
        clauses = [c.strip() for c in self.clause_breaker_re.split(text) if c and c.strip()]
        return clauses if clauses else [text]

    def _is_span_negated(self, clause: str, start: int, end: int, lang: LangCode) -> bool:
        pre_text = clause[:start]
        post_text = clause[end:]
        pre_tokens = re.findall(r"\w+", pre_text)[-self.window_tokens :]
        post_tokens = re.findall(r"\w+", post_text)[: self.window_tokens]
        pre_window = " ".join(pre_tokens)
        post_window = " ".join(post_tokens)

        for pat in self._pre_neg[lang]:
            if pat.search(pre_window):
                return True
        for pat in self._post_neg[lang]:
            if pat.search(post_window):
                return True
        return False

    def match_attribute(self, text: str, attr: str, lang: LangCode) -> MatchOutcome:
        """Evaluate one attribute on a listing text with clause-bounded NegEx."""
        spec = self._compiled[lang][attr]
        clauses = self._split_clauses(text)

        raw_aff_hit = False
        unnegated_span: str | None = None
        negation_detected = False
        explicit_neg_hit = False
        ambig_hit = False

        for clause in clauses:
            for n_pat in spec["negative_phrases"]:
                if n_pat.search(clause):
                    explicit_neg_hit = True
                    negation_detected = True

            for a_pat in spec["ambiguous"]:
                if a_pat.search(clause):
                    ambig_hit = True

            for aff_pat in spec["affirmative"]:
                for m in aff_pat.finditer(clause):
                    raw_aff_hit = True
                    if self._is_span_negated(clause, m.start(), m.end(), lang):
                        negation_detected = True
                        explicit_neg_hit = True
                    elif unnegated_span is None:
                        unnegated_span = m.group(0)

        return MatchOutcome(
            raw_affirmative_hit=raw_aff_hit,
            affirmative_unnegated=unnegated_span is not None,
            explicit_negative_hit=explicit_neg_hit,
            ambiguous_hit=ambig_hit,
            negation_detected=negation_detected,
            matched_span=unnegated_span,
        )

    def match_all(self, text: str, lang: LangCode) -> dict[str, MatchOutcome]:
        """Evaluate all 6 primary attributes plus area_de_servico."""
        attrs = list(ATTRIBUTE_KEYS) + ["area_de_servico"]
        return {attr: self.match_attribute(text, attr, lang) for attr in attrs}


def generate_tristate_labels(
    struct_flag: bool,
    outcome: MatchOutcome,
) -> tuple[int, int, int]:
    """Apply Section 3.1 tri-state anchoring + masking rules.

    Returns (y_ic, m_ic, ambig_ic).
    """
    # Ambiguous cue without explicit unnegated affirmative evidence -> mask out.
    if outcome.ambiguous_hit and not outcome.affirmative_unnegated:
        return 0, 0, 1

    if struct_flag:
        if outcome.affirmative_unnegated and not outcome.explicit_negative_hit:
            return 1, 1, 0  # Anchored positive
        # Structurally flagged, absent or negated in text -> masked (avoid FN)
        return 0, 0, 0

    # struct_flag is False
    if outcome.affirmative_unnegated and not outcome.explicit_negative_hit:
        # Text confirms attribute, portal metadata omitted it -> mask out!
        return 0, 0, 0

    # Reliable negative (absent or explicitly negated in text, absent in metadata)
    return 0, 1, 0


def cleanlab_mask_noisy_silver(
    texts: Sequence[str],
    y_mat: np.ndarray,
    m_mat: np.ndarray,
    seed: int = 42,
    n_splits: int = 5,
) -> tuple[np.ndarray, dict[str, int]]:
    """Run Confident Learning (cleanlab) per attribute on m_ic == 1 rows.

    Any sample flagged as a label issue is masked (m_ic = 0) prior to transformer pretraining.
    """
    m_out = m_mat.copy()
    masked_counts: dict[str, int] = {}

    for j, attr in enumerate(ATTRIBUTE_KEYS):
        active_idx = np.where(m_mat[:, j] == 1)[0]
        y_col = y_mat[active_idx, j].astype(int)
        pos_count = int((y_col == 1).sum())
        neg_count = int((y_col == 0).sum())
        if len(active_idx) < 50 or min(pos_count, neg_count) < n_splits:
            masked_counts[attr] = 0
            continue

        oof_probs = np.zeros((len(active_idx), 2), dtype=np.float64)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        active_texts = [texts[i] for i in active_idx]

        for tr_i, va_i in skf.split(active_texts, y_col):
            vec = FeatureUnion(
                [
                    ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000)),
                    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=20000)),
                ]
            )
            X_tr = vec.fit_transform([active_texts[k] for k in tr_i])
            X_va = vec.transform([active_texts[k] for k in va_i])
            clf = LogisticRegression(max_iter=500, C=1.0, class_weight="balanced", random_state=seed)
            clf.fit(X_tr, y_col[tr_i])
            oof_probs[va_i] = clf.predict_proba(X_va)

        issues = find_label_issues(
            labels=y_col,
            pred_probs=oof_probs,
            return_indices_ranked_by="self_confidence",
        )
        for rel_i in issues:
            m_out[active_idx[rel_i], j] = 0.0
        masked_counts[attr] = int(len(issues))

    return m_out, masked_counts
