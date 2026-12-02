"""Metrics checked against hand-computed values and against scikit-learn."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score, f1_score

from mab.evaluation.metrics import (
    expected_calibration_error,
    macro_f1,
    normalised_confusion,
    summary,
    unweighted_average_recall,
)
from mab.evaluation.stats import bootstrap_over_actors, cohen_kappa, mcnemar, wilcoxon_over_folds


def test_uar_computed_by_hand():
    # "happy": 2 of 3 correct; "sad": 1 of 1 correct. UAR = (2/3 + 1)/2.
    y_true = ["happy", "happy", "happy", "sad"]
    y_pred = ["happy", "happy", "sad", "sad"]
    assert unweighted_average_recall(y_true, y_pred) == pytest.approx((2 / 3 + 1.0) / 2)


def test_uar_is_not_fooled_by_the_majority_class():
    y_true = ["a"] * 9 + ["b"]
    always_a = ["a"] * 10
    assert unweighted_average_recall(y_true, always_a) == pytest.approx(0.5)


def test_uar_and_macro_f1_match_scikit_learn(rng):
    y_true = rng.choice(list("abcdef"), size=200)
    y_pred = rng.choice(list("abcdef"), size=200)
    assert unweighted_average_recall(y_true, y_pred) == pytest.approx(
        balanced_accuracy_score(y_true, y_pred)
    )
    assert macro_f1(y_true, y_pred) == pytest.approx(f1_score(y_true, y_pred, average="macro"))


def test_perfect_confidence_on_perfect_predictions_is_calibrated():
    probabilities = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert expected_calibration_error(["a", "b"], probabilities, ["a", "b"]) == pytest.approx(0.0)


def test_confident_and_wrong_is_maximally_miscalibrated():
    probabilities = np.array([[1.0, 0.0], [1.0, 0.0]])
    assert expected_calibration_error(["b", "b"], probabilities, ["a", "b"]) == pytest.approx(1.0)


def test_normalised_confusion_rows_sum_to_one():
    matrix = normalised_confusion(["a", "a", "b"], ["a", "b", "b"], ["a", "b"])
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0)


def test_summary_reports_every_headline_metric():
    scores = summary(["a", "b"], ["a", "b"], np.array([[0.9, 0.1], [0.2, 0.8]]), ["a", "b"])
    assert set(scores) >= {"uar", "macro_f1", "accuracy", "ece", "n"}
    assert scores["uar"] == 1.0


def test_bootstrap_interval_brackets_the_estimate():
    y_true = ["a", "b"] * 20
    y_pred = ["a", "b"] * 18 + ["b", "a"] * 2
    actors = [f"actor_{i % 8}" for i in range(40)]
    interval = bootstrap_over_actors(y_true, y_pred, actors, n_resamples=200, seed=0)
    assert interval.low <= interval.estimate <= interval.high
    assert 0.0 <= interval.low <= interval.high <= 1.0


def test_bootstrap_resamples_actors_not_clips():
    """A single actor repeated must give a degenerate interval, not a narrow one."""
    interval = bootstrap_over_actors(
        ["a"] * 10, ["a"] * 9 + ["b"], ["actor_0"] * 10, n_resamples=100, seed=0
    )
    assert interval.low == interval.high == interval.estimate


def test_wilcoxon_handles_identical_folds():
    result = wilcoxon_over_folds([0.5] * 6, [0.5] * 6)
    assert result["p_value"] == 1.0
    assert result["mean_difference"] == 0.0


def test_mcnemar_detects_a_one_sided_difference():
    y_true = ["a"] * 10
    result = mcnemar(y_true, ["a"] * 10, ["b"] * 10)
    assert result["only_a_correct"] == 10
    assert result["p_value"] < 0.01


def test_kappa_is_one_for_identical_labels():
    assert cohen_kappa(["a", "b", "c"], ["a", "b", "c"]) == pytest.approx(1.0)
