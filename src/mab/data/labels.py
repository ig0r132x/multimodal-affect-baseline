"""Emotion label vocabularies and the mapping between the two datasets.

RAVDESS has eight emotions and CREMA-D six. Cross-dataset work uses the six
labels they share; ``calm`` and ``surprise`` are dropped from RAVDESS.
"""

from __future__ import annotations

from typing import Final

RAVDESS_EMOTIONS: Final[dict[str, str]] = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprise",
}

RAVDESS_INTENSITIES: Final[dict[str, str]] = {"01": "normal", "02": "strong"}

RAVDESS_STATEMENTS: Final[dict[str, str]] = {
    "01": "Kids are talking by the door",
    "02": "Dogs are sitting by the door",
}

CREMAD_EMOTIONS: Final[dict[str, str]] = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fearful",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}

CREMAD_INTENSITIES: Final[dict[str, str]] = {
    "LO": "low",
    "MD": "medium",
    "HI": "high",
    "XX": "unspecified",
}

#: Labels shared by both datasets, in a fixed order used by every model.
SHARED_EMOTIONS: Final[tuple[str, ...]] = (
    "angry",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad",
)

#: RAVDESS-only labels, excluded from cross-dataset experiments.
RAVDESS_ONLY_EMOTIONS: Final[tuple[str, ...]] = ("calm", "surprise")


def label_set(name: str) -> tuple[str, ...]:
    """Return an ordered label vocabulary by name (``ravdess8`` or ``shared6``)."""
    match name:
        case "ravdess8":
            return tuple(sorted(RAVDESS_EMOTIONS.values()))
        case "shared6":
            return SHARED_EMOTIONS
        case _:
            raise ValueError(f"unknown label set: {name!r}")


def to_shared(emotion: str) -> str | None:
    """Map an emotion onto the shared six-class vocabulary, or ``None`` if absent."""
    return emotion if emotion in SHARED_EMOTIONS else None
