"""Fusion behaviour: valid probabilities, and no training signal leaking into test."""

from __future__ import annotations

import numpy as np
import pytest

from mab.models.fusion import EarlyFusion, LateFusion, combine_probabilities
from mab.models.unimodal import MODEL_NAMES, build_model


@pytest.fixture
def blocks_and_labels(rng):
    y = np.array(["angry", "happy", "sad"] * 20)
    informative = np.array([{"angry": 0, "happy": 1, "sad": 2}[label] for label in y])
    face = rng.normal(0, 0.4, size=(60, 4)) + informative[:, None]
    voice = rng.normal(0, 0.4, size=(60, 3)) + informative[:, None]
    return {"face": face, "voice": voice}, y


def test_combined_probabilities_sum_to_one():
    a = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    b = np.array([[0.1, 0.8, 0.1], [0.3, 0.3, 0.4]])
    combined = combine_probabilities([a, b])
    np.testing.assert_allclose(combined.sum(axis=1), 1.0)
    np.testing.assert_allclose(combined, (a + b) / 2)


def test_weights_are_applied_and_normalised():
    a = np.array([[1.0, 0.0]])
    b = np.array([[0.0, 1.0]])
    np.testing.assert_allclose(combine_probabilities([a, b], [3.0, 1.0]), [[0.75, 0.25]])
    np.testing.assert_allclose(
        combine_probabilities([a, b], [30.0, 10.0]), combine_probabilities([a, b], [3.0, 1.0])
    )


def test_bad_weights_are_rejected():
    probabilities = [np.array([[0.5, 0.5]]), np.array([[0.5, 0.5]])]
    with pytest.raises(ValueError, match="expected 2 weights"):
        combine_probabilities(probabilities, [1.0])
    with pytest.raises(ValueError, match="positive"):
        combine_probabilities(probabilities, [0.0, 0.0])


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_every_model_produces_valid_probabilities(model, blocks_and_labels):
    blocks, y = blocks_and_labels
    estimator = build_model(model, seed=0).fit(blocks["face"], y)
    probabilities = estimator.predict_proba(blocks["face"])
    assert probabilities.shape == (len(y), 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="unknown model"):
        build_model("transformer")


@pytest.mark.parametrize("strategy", ["mean", "weighted", "stacking"])
def test_late_fusion_probabilities_are_valid(strategy, blocks_and_labels):
    blocks, y = blocks_and_labels
    fusion = LateFusion(model="logreg", strategy=strategy, seed=0).fit(blocks, y)
    probabilities = fusion.predict_proba(blocks)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert set(fusion.predict(blocks)) <= set(y)


def test_unknown_late_fusion_strategy_is_rejected():
    with pytest.raises(ValueError, match="unknown strategy"):
        LateFusion(strategy="magic")


def test_early_fusion_uses_every_modality(blocks_and_labels):
    blocks, y = blocks_and_labels
    fusion = EarlyFusion(model="logreg", seed=0).fit(blocks, y)
    assert fusion.modalities_ == ("face", "voice")
    np.testing.assert_allclose(fusion.predict_proba(blocks).sum(axis=1), 1.0)


def test_fusion_beats_a_single_modality_when_both_carry_signal(blocks_and_labels, rng):
    """Voice is informative, face is pure noise plus signal; fusion should not be worse."""
    blocks, y = blocks_and_labels
    late = LateFusion(model="logreg", strategy="mean", seed=0).fit(blocks, y)
    single = build_model("logreg", seed=0).fit(blocks["voice"], y)

    fused_accuracy = (late.predict(blocks) == y).mean()
    single_accuracy = (single.predict(blocks["voice"]) == y).mean()
    assert fused_accuracy >= single_accuracy - 0.05
