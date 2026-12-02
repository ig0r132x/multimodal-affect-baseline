"""Early and late fusion of the face, eye and voice modalities.

Early fusion concatenates the feature vectors and trains a single model. Late
fusion trains one model per modality and combines their class probabilities,
either by averaging, by weights learned on the training fold, or by stacking a
logistic regression on top of the concatenated probabilities.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from mab.models.unimodal import build_model

LATE_FUSION_STRATEGIES = ("mean", "weighted", "stacking")


class EarlyFusion(BaseEstimator, ClassifierMixin):
    """Concatenate the modality feature blocks and fit one classifier."""

    def __init__(self, model: str = "logreg", seed: int = 0) -> None:
        self.model = model
        self.seed = seed

    def fit(self, blocks: Mapping[str, np.ndarray], y: np.ndarray) -> EarlyFusion:
        self.modalities_ = tuple(blocks)
        self.estimator_ = build_model(self.model, seed=self.seed)
        self.estimator_.fit(_concat(blocks, self.modalities_), y)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, blocks: Mapping[str, np.ndarray]) -> np.ndarray:
        return self.estimator_.predict_proba(_concat(blocks, self.modalities_))

    def predict(self, blocks: Mapping[str, np.ndarray]) -> np.ndarray:
        return self.estimator_.predict(_concat(blocks, self.modalities_))


class LateFusion(BaseEstimator, ClassifierMixin):
    """Train one classifier per modality and combine their probabilities.

    Args:
        model: base classifier used for every modality.
        strategy: ``mean``, ``weighted`` (per-modality weights fitted by grid
            search on out-of-fold training predictions) or ``stacking``.
        seed: random seed.
        inner_folds: folds of the inner cross-validation used to produce the
            out-of-fold probabilities that the combiner is fitted on. The inner
            split is stratified by label; actor-level nesting is v0.2 work and is
            noted as a limitation in the technical report.
    """

    def __init__(
        self,
        model: str = "logreg",
        strategy: str = "mean",
        seed: int = 0,
        inner_folds: int = 3,
    ) -> None:
        if strategy not in LATE_FUSION_STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}; expected {LATE_FUSION_STRATEGIES}")
        self.model = model
        self.strategy = strategy
        self.seed = seed
        self.inner_folds = inner_folds

    def fit(self, blocks: Mapping[str, np.ndarray], y: np.ndarray) -> LateFusion:
        self.modalities_ = tuple(blocks)
        self.estimators_ = {m: build_model(self.model, seed=self.seed) for m in self.modalities_}

        oof: dict[str, np.ndarray] = {}
        cv = StratifiedKFold(n_splits=self.inner_folds, shuffle=True, random_state=self.seed)
        for modality in self.modalities_:
            x = blocks[modality]
            if self.strategy != "mean":
                oof[modality] = cross_val_predict(
                    build_model(self.model, seed=self.seed), x, y, cv=cv, method="predict_proba"
                )
            self.estimators_[modality].fit(x, y)

        self.classes_ = self.estimators_[self.modalities_[0]].classes_
        self.weights_ = np.ones(len(self.modalities_)) / len(self.modalities_)
        self.combiner_ = None

        if self.strategy == "weighted":
            self.weights_ = _fit_weights([oof[m] for m in self.modalities_], y, self.classes_)
        elif self.strategy == "stacking":
            self.combiner_ = LogisticRegression(max_iter=2000, random_state=self.seed)
            self.combiner_.fit(np.hstack([oof[m] for m in self.modalities_]), y)
        return self

    def predict_proba(self, blocks: Mapping[str, np.ndarray]) -> np.ndarray:
        probabilities = [self.estimators_[m].predict_proba(blocks[m]) for m in self.modalities_]
        if self.strategy == "stacking":
            return self.combiner_.predict_proba(np.hstack(probabilities))
        return combine_probabilities(probabilities, self.weights_)

    def predict(self, blocks: Mapping[str, np.ndarray]) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(blocks), axis=1)]


def combine_probabilities(
    probabilities: Sequence[np.ndarray], weights: Sequence[float] | None = None
) -> np.ndarray:
    """Weighted average of per-modality probability matrices; rows sum to 1."""
    stacked = np.stack([np.asarray(p, dtype=float) for p in probabilities])
    if weights is None:
        weights = np.ones(len(stacked)) / len(stacked)
    w = np.asarray(weights, dtype=float)
    if w.shape != (len(stacked),):
        raise ValueError(f"expected {len(stacked)} weights, got {w.shape}")
    if w.sum() <= 0:
        raise ValueError("weights must sum to a positive value")

    combined = np.tensordot(w / w.sum(), stacked, axes=(0, 0))
    return combined / combined.sum(axis=1, keepdims=True)


def _fit_weights(
    probabilities: Sequence[np.ndarray], y: np.ndarray, classes: np.ndarray, steps: int = 11
) -> np.ndarray:
    """Grid-search simplex weights that maximise unweighted average recall."""
    from itertools import product

    from mab.evaluation.metrics import unweighted_average_recall

    grid = np.linspace(0.0, 1.0, steps)
    best_weights = np.ones(len(probabilities)) / len(probabilities)
    best_score = -np.inf
    for candidate in product(grid, repeat=len(probabilities)):
        w = np.asarray(candidate)
        if w.sum() <= 0:
            continue
        predicted = classes[np.argmax(combine_probabilities(probabilities, w), axis=1)]
        score = unweighted_average_recall(y, predicted)
        if score > best_score:
            best_score, best_weights = score, w / w.sum()
    return best_weights


def _concat(blocks: Mapping[str, np.ndarray], order: Sequence[str]) -> np.ndarray:
    return np.hstack([np.asarray(blocks[m], dtype=float) for m in order])
