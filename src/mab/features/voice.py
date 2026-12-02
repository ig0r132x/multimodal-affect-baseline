"""Vocal features: openSMILE eGeMAPSv02 functionals (88 per clip).

eGeMAPS is the standard minimal parameter set in affective computing, which
makes these numbers comparable with the published literature rather than only
with themselves.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

TARGET_SAMPLE_RATE = 16_000
FEATURE_SET = "eGeMAPSv02"
N_FEATURES = 88


def load_audio(path: str | Path, sample_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Load mono audio at ``sample_rate`` from a video or audio file.

    Raises:
        ImportError: if the ``features`` extra is not installed.
        ValueError: if the file carries no audio stream.
    """
    try:
        import librosa
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError("librosa is required to read audio: `uv sync --extra features`") from exc

    audio, _ = librosa.load(str(path), sr=sample_rate, mono=True)
    if audio.size == 0:
        raise ValueError(f"no audio stream in {path}")
    return audio.astype(np.float32)


def extract_from_audio(
    audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE
) -> dict[str, float]:
    """Compute the eGeMAPSv02 functionals for one waveform."""
    smile = _smile()
    frame = smile.process_signal(np.asarray(audio, dtype=np.float32), sample_rate)
    values = frame.iloc[0]
    return {f"voice_{name}": float(value) for name, value in values.items()}


def extract(path: str | Path, sample_rate: int = TARGET_SAMPLE_RATE) -> dict[str, float]:
    """Voice feature vector for one clip."""
    return extract_from_audio(load_audio(path, sample_rate), sample_rate)


def feature_names() -> list[str]:
    """The 88 eGeMAPSv02 feature names, prefixed, in openSMILE's own order."""
    return [f"voice_{name}" for name in _smile().feature_names]


@lru_cache(maxsize=1)
def _smile():  # noqa: ANN202
    try:
        import opensmile
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "opensmile is required for voice features: `uv sync --extra features`"
        ) from exc

    return opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )
