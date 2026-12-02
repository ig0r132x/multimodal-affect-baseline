"""Eye-related features: openness, blinks and an iris-based gaze proxy.

These reuse the MediaPipe pass performed in :mod:`mab.features.face`, so a clip
is decoded once for both modalities.

Caveat recorded up front: RAVDESS and CREMA-D clips last roughly three to four
seconds, so a blink rate estimated from them is noisy. It is reported as a
feature, not as a reliable physiological measure.
"""

from __future__ import annotations

import numpy as np

from mab.features.aggregate import empty_vector, summarise
from mab.features.face import (
    LEFT_EYE_BOTTOM,
    LEFT_EYE_INNER,
    LEFT_EYE_OUTER,
    LEFT_EYE_TOP,
    LEFT_IRIS,
    RIGHT_EYE_BOTTOM,
    RIGHT_EYE_INNER,
    RIGHT_EYE_OUTER,
    RIGHT_EYE_TOP,
    RIGHT_IRIS,
    FaceSignals,
    normalise_landmarks,
)

EYE_CHANNELS: tuple[str, ...] = (
    "ear_left",
    "ear_right",
    "ear_mean",
    "ear_asymmetry",
    "iris_x_left",
    "iris_y_left",
    "iris_x_right",
    "iris_y_right",
    "gaze_x",
    "gaze_y",
)

#: Eye aspect ratio below this counts as a closed eye.
BLINK_THRESHOLD = 0.18


def frame_descriptors(landmarks: np.ndarray) -> np.ndarray:
    """Eye descriptors for one normalised landmark frame."""
    if np.isnan(landmarks).all():
        return np.full(len(EYE_CHANNELS), np.nan)

    left = _eye_aspect_ratio(
        landmarks, LEFT_EYE_OUTER, LEFT_EYE_INNER, LEFT_EYE_TOP, LEFT_EYE_BOTTOM
    )
    right = _eye_aspect_ratio(
        landmarks, RIGHT_EYE_INNER, RIGHT_EYE_OUTER, RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM
    )
    lx, ly = _iris_offset(
        landmarks, LEFT_IRIS, LEFT_EYE_OUTER, LEFT_EYE_INNER, LEFT_EYE_TOP, LEFT_EYE_BOTTOM
    )
    rx, ry = _iris_offset(
        landmarks, RIGHT_IRIS, RIGHT_EYE_INNER, RIGHT_EYE_OUTER, RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM
    )

    return np.array(
        [
            left,
            right,
            (left + right) / 2.0,
            abs(left - right),
            lx,
            ly,
            rx,
            ry,
            (lx + rx) / 2.0,
            (ly + ry) / 2.0,
        ]
    )


def frame_matrix(signals: FaceSignals) -> tuple[np.ndarray, list[str]]:
    """Build the ``(n_frames, n_channels)`` eye matrix."""
    matrix = np.stack(
        [frame_descriptors(normalise_landmarks(frame)) for frame in signals.landmarks]
    )
    return matrix, [f"eye_{name}" for name in EYE_CHANNELS]


def extract(signals: FaceSignals) -> dict[str, float]:
    """Eye feature vector for one clip, with clip-level blink and gaze measures."""
    matrix, names = frame_matrix(signals)
    features = summarise(matrix, names) if signals.n_detected else empty_vector(names)

    ear = matrix[:, EYE_CHANNELS.index("ear_mean")]
    duration = signals.n_frames / signals.fps if signals.fps else 0.0
    blinks = count_blinks(ear)
    features["eye_blink_count"] = float(blinks)
    features["eye_blink_rate_per_min"] = float(blinks / duration * 60.0) if duration else 0.0
    features["eye_gaze_dispersion"] = _dispersion(
        matrix[:, EYE_CHANNELS.index("gaze_x")], matrix[:, EYE_CHANNELS.index("gaze_y")]
    )
    return features


def count_blinks(ear: np.ndarray, threshold: float = BLINK_THRESHOLD) -> int:
    """Count runs of consecutive frames whose eye aspect ratio is below ``threshold``."""
    closed = np.asarray(ear, dtype=float) < threshold
    closed = np.nan_to_num(closed.astype(float), nan=0.0).astype(bool)
    if not closed.any():
        return 0
    return int(np.count_nonzero(np.diff(closed.astype(int)) == 1) + int(closed[0]))


def _eye_aspect_ratio(p: np.ndarray, outer: int, inner: int, top: int, bottom: int) -> float:
    width = float(np.linalg.norm(p[inner, :2] - p[outer, :2]))
    height = float(abs(p[top, 1] - p[bottom, 1]))
    return height / width if width > 1e-6 else np.nan


def _iris_offset(
    p: np.ndarray, iris: tuple[int, ...], outer: int, inner: int, top: int, bottom: int
) -> tuple[float, float]:
    """Iris centre relative to the eye box, in [-1, 1] on each axis.

    This is a geometric proxy for gaze direction, not a calibrated gaze estimate.
    """
    centre = p[list(iris), :2].mean(axis=0)
    x0, x1 = float(p[outer, 0]), float(p[inner, 0])
    y0, y1 = float(p[top, 1]), float(p[bottom, 1])
    half_w, half_h = (x1 - x0) / 2.0, (y1 - y0) / 2.0
    x = (centre[0] - (x0 + x1) / 2.0) / half_w if abs(half_w) > 1e-6 else np.nan
    y = (centre[1] - (y0 + y1) / 2.0) / half_h if abs(half_h) > 1e-6 else np.nan
    return float(x), float(y)


def _dispersion(x: np.ndarray, y: np.ndarray) -> float:
    """Mean distance of the gaze proxy from its own centre, over observed frames."""
    mask = ~(np.isnan(x) | np.isnan(y))
    if mask.sum() < 2:
        return 0.0
    gx, gy = x[mask], y[mask]
    return float(np.mean(np.hypot(gx - gx.mean(), gy - gy.mean())))
