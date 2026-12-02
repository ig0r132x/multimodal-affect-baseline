"""Metrics for the baseline.

Unweighted average recall (UAR) is the headline metric: it is the mean of the
per-class recalls, the convention in affective computing, and unlike accuracy it
is not flattered by predicting the majority class.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score


def unweighted_average_recall(y_true: Sequence, y_pred: Sequence) -> float:
    """Mean of the per-class recalls (also known as balanced accuracy)."""
    return float(recall_score(y_true, y_pred, average="macro", zero_division=0))


def macro_f1(y_true: Sequence, y_pred: Sequence) -> float:
    """Unweighted mean of the per-class F1 scores."""
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def accuracy(y_true: Sequence, y_pred: Sequence) -> float:
    """Overall proportion of correct predictions."""
    return float(accuracy_score(y_true, y_pred))


def expected_calibration_error(
    y_true: Sequence, probabilities: np.ndarray, classes: Sequence, n_bins: int = 10
) -> float:
    """Expected calibration error of the predicted class confidence.

    A system meant to support clinical observation has to know when it is
    unsure, so calibration is reported next to accuracy rather than instead of it.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    classes = np.asarray(classes)
    confidence = probabilities.max(axis=1)
    predicted = classes[probabilities.argmax(axis=1)]
    correct = (predicted == np.asarray(y_true)).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    error = 0.0
    for low, high in itertools.pairwise(edges):
        in_bin = (confidence > low) & (confidence <= high)
        if not in_bin.any():
            continue
        error += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(error)


def summary(
    y_true: Sequence,
    y_pred: Sequence,
    probabilities: np.ndarray | None = None,
    classes: Sequence | None = None,
) -> dict[str, float]:
    """All scalar metrics for one set of predictions."""
    scores = {
        "uar": unweighted_average_recall(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred),
        "accuracy": accuracy(y_true, y_pred),
        "n": float(len(y_true)),
    }
    if probabilities is not None and classes is not None:
        scores["ece"] = expected_calibration_error(y_true, probabilities, classes)
    return scores


def normalised_confusion(y_true: Sequence, y_pred: Sequence, labels: Sequence) -> np.ndarray:
    """Row-normalised confusion matrix (each row is a true class)."""
    return confusion_matrix(y_true, y_pred, labels=list(labels), normalize="true")
