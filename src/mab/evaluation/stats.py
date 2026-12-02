"""Uncertainty and significance.

With 24 actors in RAVDESS, confidence intervals are wide. Resampling actors
rather than clips keeps that honest: clip-level bootstrapping would pretend
there are far more independent observations than there are people.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from mab.evaluation.metrics import unweighted_average_recall


@dataclass(frozen=True, slots=True)
class Interval:
    """A point estimate with a percentile bootstrap interval."""

    estimate: float
    low: float
    high: float

    def as_dict(self, prefix: str = "") -> dict[str, float]:
        return {
            f"{prefix}estimate": self.estimate,
            f"{prefix}ci_low": self.low,
            f"{prefix}ci_high": self.high,
        }


def bootstrap_over_actors(
    y_true: Sequence,
    y_pred: Sequence,
    actors: Sequence,
    metric: Callable[[Sequence, Sequence], float] = unweighted_average_recall,
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Bootstrap a metric by resampling actors with replacement."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    actors = np.asarray(actors)

    unique = np.unique(actors)
    positions = {actor: np.flatnonzero(actors == actor) for actor in unique}
    rng = np.random.default_rng(seed)

    scores = np.empty(n_resamples)
    for i in range(n_resamples):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        index = np.concatenate([positions[a] for a in drawn])
        scores[i] = metric(y_true[index], y_pred[index])

    tail = (1.0 - confidence) / 2.0 * 100.0
    return Interval(
        estimate=float(metric(y_true, y_pred)),
        low=float(np.percentile(scores, tail)),
        high=float(np.percentile(scores, 100.0 - tail)),
    )


def wilcoxon_over_folds(a: Sequence[float], b: Sequence[float]) -> dict[str, float]:
    """Paired Wilcoxon signed-rank test over per-fold scores.

    With six folds this test has very little power, so it is reported alongside
    the effect size and never used on its own to claim an improvement.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired scores must have the same length")
    difference = a - b
    if np.allclose(difference, 0.0):
        return {"statistic": 0.0, "p_value": 1.0, "mean_difference": 0.0, "n_folds": float(len(a))}

    result = stats.wilcoxon(a, b)
    return {
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "mean_difference": float(difference.mean()),
        "n_folds": float(len(a)),
    }


def mcnemar(y_true: Sequence, pred_a: Sequence, pred_b: Sequence) -> dict[str, float]:
    """Exact McNemar test comparing two sets of predictions on the same clips."""
    y_true = np.asarray(y_true)
    correct_a = np.asarray(pred_a) == y_true
    correct_b = np.asarray(pred_b) == y_true

    only_a = int(np.sum(correct_a & ~correct_b))
    only_b = int(np.sum(~correct_a & correct_b))
    n = only_a + only_b
    p_value = 1.0 if n == 0 else float(stats.binomtest(only_a, n, 0.5).pvalue)
    return {"only_a_correct": float(only_a), "only_b_correct": float(only_b), "p_value": p_value}


def cohen_kappa(a: Sequence, b: Sequence, labels: Sequence | None = None) -> float:
    """Cohen's kappa between two sets of categorical labels."""
    from sklearn.metrics import cohen_kappa_score

    return float(cohen_kappa_score(a, b, labels=list(labels) if labels is not None else None))
