"""Baseline E0b: TF-IDF (word 1-2 + char_wb 3-5) with 6 independent Logistic Regressions."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from vereda_evidence.calibration import stable_sigmoid
from vereda_evidence.schemas import ATTRIBUTE_KEYS


class TfidfLinearExtractor:
    """Masked multi-label TF-IDF + LogisticRegression baseline."""

    def __init__(
        self,
        seed: int = 42,
        c_reg: float = 1.0,
        max_word_features: int = 25000,
        max_char_features: int = 35000,
    ) -> None:
        self.seed = seed
        self.c_reg = c_reg
        self.model_id = f"tfidf_logreg_s{seed}"
        self.vectorizer = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=1,
                        sublinear_tf=True,
                        max_features=max_word_features,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=2,
                        sublinear_tf=True,
                        max_features=max_char_features,
                    ),
                ),
            ]
        )
        self.classifiers: dict[str, LogisticRegression | None] = {}
        self.constant_probs: dict[str, float] = {}

    def fit(
        self,
        texts: Sequence[str],
        y_mat: np.ndarray,
        m_mat: np.ndarray,
    ) -> "TfidfLinearExtractor":
        """Fit shared TF-IDF vocabulary and 6 per-attribute masked binary classifiers."""
        X = self.vectorizer.fit_transform(list(texts))
        y_arr = np.asarray(y_mat, dtype=np.int32)
        m_arr = np.asarray(m_mat, dtype=bool)

        for j, attr in enumerate(ATTRIBUTE_KEYS):
            valid = m_arr[:, j]
            y_col = y_arr[valid, j]
            if len(y_col) == 0:
                self.classifiers[attr] = None
                self.constant_probs[attr] = 0.05
                continue
            uniq = np.unique(y_col)
            if len(uniq) < 2:
                self.classifiers[attr] = None
                self.constant_probs[attr] = 0.99 if uniq[0] == 1 else 0.01
                continue

            clf = LogisticRegression(
                C=self.c_reg,
                max_iter=1000,
                class_weight="balanced",
                random_state=self.seed,
            )
            clf.fit(X[valid], y_col)
            self.classifiers[attr] = clf
        return self

    def predict_logits(self, texts: Sequence[str]) -> np.ndarray:
        """Return decision function logits of shape (N, 6)."""
        X = self.vectorizer.transform(list(texts))
        logits = np.zeros((len(texts), len(ATTRIBUTE_KEYS)), dtype=np.float64)
        for j, attr in enumerate(ATTRIBUTE_KEYS):
            clf = self.classifiers[attr]
            if clf is None:
                p = np.clip(self.constant_probs[attr], 1e-4, 1.0 - 1e-4)
                logits[:, j] = np.log(p / (1.0 - p))
            else:
                logits[:, j] = clf.decision_function(X)
        return logits

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Return sigmoid probabilities of shape (N, 6)."""
        return stable_sigmoid(self.predict_logits(texts))
