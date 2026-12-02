"""Shared fixtures.

The real clips cannot be committed (RAVDESS is CC BY-NC-SA and CREMA-D has its
own terms), so the tests build synthetic clips and synthetic feature caches
instead. Everything here is generated, never recorded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mab.data.labels import SHARED_EMOTIONS
from mab.data.splits import RAVDESS_ACTORS


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture
def synthetic_features(rng: np.random.Generator) -> dict[str, pd.DataFrame]:
    """Feature tables for 24 actors, with a signal a classifier can actually learn.

    Each emotion shifts the mean of a different feature, so a working pipeline
    should beat the majority baseline while the majority baseline stays at chance.
    """
    emotions = list(SHARED_EMOTIONS)
    frames: dict[str, pd.DataFrame] = {}

    for modality, n_features in (("face", 8), ("eyes", 5), ("voice", 6)):
        rows = []
        for actor in RAVDESS_ACTORS:
            actor_bias = rng.normal(0, 0.3, size=n_features)
            for emotion_index, emotion in enumerate(emotions):
                for repeat in range(3):
                    values = rng.normal(0, 0.5, size=n_features) + actor_bias
                    values[emotion_index % n_features] += 3.0
                    rows.append(
                        {
                            "clip_id": f"{actor}_{emotion}_{repeat}",
                            "actor": actor,
                            "emotion": emotion,
                            "dataset": "ravdess",
                        }
                        | {f"{modality}_f{i}": v for i, v in enumerate(values)}
                    )
        frames[modality] = pd.DataFrame(rows)
    return frames


@pytest.fixture
def feature_cache(tmp_path, synthetic_features):
    """Write the synthetic features to Parquet, mimicking `make features`."""
    directory = tmp_path / "features"
    directory.mkdir()
    for modality, frame in synthetic_features.items():
        frame.to_parquet(directory / f"ravdess_{modality}.parquet", index=False)
    return directory
