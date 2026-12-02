"""Turn a per-frame signal matrix into one fixed-length vector per clip.

Every modality produces a ``(n_frames, n_channels)`` matrix. The same seven
functionals are applied to each channel so that feature vectors from different
clips are comparable regardless of clip length.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

#: Functionals applied to every per-frame channel, in a fixed order.
FUNCTIONALS: tuple[str, ...] = ("mean", "std", "min", "max", "p10", "p90", "mean_abs_delta")


def summarise(frames: np.ndarray, channel_names: Sequence[str]) -> dict[str, float]:
    """Summarise a per-frame matrix over time.

    Args:
        frames: array of shape ``(n_frames, n_channels)``. Frames where the signal
            was not available must be filled with ``NaN``, not zeros.
        channel_names: one name per channel.

    Returns:
        A mapping ``"<channel>__<functional>" -> value``. Channels with no usable
        frame yield ``0.0``, which keeps the vector length fixed even for clips
        where no face was detected.
    """
    frames = np.asarray(frames, dtype=float)
    if frames.ndim == 1:
        frames = frames[None, :]
    if frames.ndim != 2 or frames.shape[1] != len(channel_names):
        raise ValueError(f"expected a (n_frames, {len(channel_names)}) matrix, got {frames.shape}")

    n_channels = frames.shape[1]
    stats = {name: np.zeros(n_channels) for name in FUNCTIONALS}

    for channel in range(n_channels):
        column = frames[:, channel]
        values = column[~np.isnan(column)]
        if values.size == 0:
            continue
        stats["mean"][channel] = values.mean()
        stats["std"][channel] = values.std(ddof=0) if values.size > 1 else 0.0
        stats["min"][channel] = values.min()
        stats["max"][channel] = values.max()
        stats["p10"][channel] = np.percentile(values, 10.0)
        stats["p90"][channel] = np.percentile(values, 90.0)
        deltas = np.abs(np.diff(values))
        stats["mean_abs_delta"][channel] = deltas.mean() if deltas.size else 0.0

    return {
        f"{name}__{functional}": float(stats[functional][channel])
        for functional in FUNCTIONALS
        for channel, name in enumerate(channel_names)
    }


def feature_names(channel_names: Sequence[str]) -> list[str]:
    """Names produced by :func:`summarise` for the given channels, in order."""
    return [f"{name}__{f}" for f in FUNCTIONALS for name in channel_names]


def empty_vector(channel_names: Sequence[str]) -> dict[str, float]:
    """All-zero vector, used when a clip yields no usable frames."""
    return dict.fromkeys(feature_names(channel_names), 0.0)
