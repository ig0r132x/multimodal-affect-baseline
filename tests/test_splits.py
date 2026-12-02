"""The split guarantees this project depends on: no actor leaks between folds."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from mab.data.splits import iter_folds, load_folds, make_ravdess_folds

VERSIONED_FOLDS = Path("splits/ravdess_folds.csv")


@pytest.fixture
def folds() -> pd.DataFrame:
    return make_ravdess_folds()


def test_every_actor_appears_exactly_once(folds):
    assert len(folds) == 24
    assert folds["actor"].nunique() == 24


def test_each_fold_has_two_women_and_two_men(folds):
    counts = folds.groupby(["fold", "sex"]).size().unstack(fill_value=0)
    assert (counts["female"] == 2).all()
    assert (counts["male"] == 2).all()


def test_folds_are_deterministic():
    assert make_ravdess_folds().equals(make_ravdess_folds())
    assert not make_ravdess_folds(seed=1).equals(make_ravdess_folds(seed=2))


def test_versioned_fold_file_matches_the_generator():
    """The committed CSV must be exactly what the code produces."""
    committed = load_folds(VERSIONED_FOLDS)
    generated = make_ravdess_folds()
    pd.testing.assert_frame_equal(
        committed.sort_values("actor").reset_index(drop=True),
        generated.sort_values("actor").reset_index(drop=True),
        check_dtype=False,
    )


def test_no_actor_is_in_both_training_and_test(folds, synthetic_features):
    metadata = synthetic_features["face"][["actor", "emotion"]]
    for _, train, test in iter_folds(metadata, folds):
        train_actors = set(metadata.iloc[train]["actor"])
        test_actors = set(metadata.iloc[test]["actor"])
        assert not train_actors & test_actors
        assert train_actors | test_actors == set(metadata["actor"])


def test_every_emotion_appears_in_every_fold(folds, synthetic_features):
    metadata = synthetic_features["face"][["actor", "emotion"]]
    all_emotions = set(metadata["emotion"])
    for _, _, test in iter_folds(metadata, folds):
        assert set(metadata.iloc[test]["emotion"]) == all_emotions


def test_unknown_actor_is_rejected(folds):
    metadata = pd.DataFrame({"actor": ["ravdess_99"], "emotion": ["happy"]})
    with pytest.raises(ValueError, match="missing from the fold table"):
        iter_folds(metadata, folds)


def test_folds_must_be_sex_balanced():
    with pytest.raises(ValueError, match="sex-balanced"):
        make_ravdess_folds(n_folds=24)
