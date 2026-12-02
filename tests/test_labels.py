"""Filename decoding and the mapping between the two label vocabularies."""

from __future__ import annotations

import pytest

from mab.data import cremad, ravdess
from mab.data.labels import (
    RAVDESS_ONLY_EMOTIONS,
    SHARED_EMOTIONS,
    label_set,
    to_shared,
)


@pytest.mark.parametrize(
    ("name", "emotion", "intensity", "actor", "sex"),
    [
        ("02-01-06-01-02-01-12.mp4", "fearful", "normal", "ravdess_12", "female"),
        ("01-01-01-01-01-01-01.mp4", "neutral", "normal", "ravdess_01", "male"),
        ("01-01-08-02-02-02-23.mp4", "surprise", "strong", "ravdess_23", "male"),
    ],
)
def test_ravdess_filenames_decode(name, emotion, intensity, actor, sex):
    clip = ravdess.parse_filename(name)
    assert (clip.emotion, clip.intensity, clip.actor, clip.sex) == (emotion, intensity, actor, sex)


@pytest.mark.parametrize(
    "name",
    [
        "02-01-06-01-02-01.mp4",  # too few fields
        "02-01-99-01-02-01-12.mp4",  # unknown emotion
        "02-01-01-02-02-01-12.mp4",  # neutral is never recorded at strong intensity
        "02-01-06-01-02-01-99.mp4",  # actor out of range
        "random_name.mp4",
    ],
)
def test_bad_ravdess_filenames_raise(name):
    with pytest.raises(ValueError):
        ravdess.parse_filename(name)


def test_cremad_filenames_decode():
    clip = cremad.parse_filename("1001_DFA_ANG_XX.mp4")
    assert clip.emotion == "angry"
    assert clip.actor == "cremad_1001"
    assert clip.sentence == "DFA"
    assert clip.intensity == "unspecified"


@pytest.mark.parametrize("name", ["1001_DFA_ANG.mp4", "1001_DFA_ZZZ_XX.mp4", "abc_DFA_ANG_XX.mp4"])
def test_bad_cremad_filenames_raise(name):
    with pytest.raises(ValueError):
        cremad.parse_filename(name)


def test_the_six_shared_labels_exist_in_both_datasets():
    ravdess_labels = set(label_set("ravdess8"))
    cremad_labels = set(cremad.CREMAD_EMOTIONS.values())
    assert set(SHARED_EMOTIONS) == ravdess_labels & cremad_labels
    assert set(RAVDESS_ONLY_EMOTIONS) == ravdess_labels - cremad_labels


def test_ravdess_only_labels_map_to_nothing():
    assert to_shared("calm") is None
    assert to_shared("surprise") is None
    assert to_shared("happy") == "happy"


def test_label_sets_are_ordered_and_stable():
    assert label_set("shared6") == SHARED_EMOTIONS
    assert len(label_set("ravdess8")) == 8
    with pytest.raises(ValueError, match="unknown label set"):
        label_set("nope")
