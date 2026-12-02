"""Feature vectors must have a fixed length, carry no NaN, and survive bad clips.

A clip where no face is detected is a normal event in video, so the pipeline
has to produce a well-formed vector for it rather than crash.
"""

from __future__ import annotations

import numpy as np
import pytest

from mab.features import eyes, face
from mab.features.aggregate import FUNCTIONALS, empty_vector, feature_names, summarise

N_LANDMARKS = 478
N_BLENDSHAPES = 52
BLENDSHAPE_NAMES = tuple(f"bs{i:02d}" for i in range(N_BLENDSHAPES))


def synthetic_landmarks(seed: int = 0, *, mouth_open: float = 0.02) -> np.ndarray:
    """A plausible frontal face: random mesh with the key indices placed by hand."""
    rng = np.random.default_rng(seed)
    points = rng.uniform(0.4, 0.6, size=(N_LANDMARKS, 3))
    placed = {
        face.LEFT_EYE_OUTER: (0.40, 0.40),
        face.LEFT_EYE_INNER: (0.46, 0.40),
        face.RIGHT_EYE_INNER: (0.54, 0.40),
        face.RIGHT_EYE_OUTER: (0.60, 0.40),
        face.LEFT_EYE_TOP: (0.43, 0.38),
        face.LEFT_EYE_BOTTOM: (0.43, 0.42),
        face.RIGHT_EYE_TOP: (0.57, 0.38),
        face.RIGHT_EYE_BOTTOM: (0.57, 0.42),
        face.MOUTH_LEFT: (0.44, 0.65),
        face.MOUTH_RIGHT: (0.56, 0.65),
        face.LIP_TOP: (0.50, 0.65 - mouth_open),
        face.LIP_BOTTOM: (0.50, 0.65 + mouth_open),
        face.LEFT_BROW: (0.43, 0.33),
        face.RIGHT_BROW: (0.57, 0.33),
        face.LEFT_BROW_INNER: (0.47, 0.34),
        face.RIGHT_BROW_INNER: (0.53, 0.34),
        face.NOSE_TIP: (0.50, 0.55),
        face.NOSE_BRIDGE: (0.50, 0.45),
        face.CHIN: (0.50, 0.80),
        face.FOREHEAD: (0.50, 0.25),
    }
    for index, (x, y) in placed.items():
        points[index, :2] = (x, y)
    for index in face.LEFT_IRIS:
        points[index, :2] = (0.43, 0.40)
    for index in face.RIGHT_IRIS:
        points[index, :2] = (0.57, 0.40)
    return points


def signals(frames: list[np.ndarray], blendshapes: np.ndarray | None = None) -> face.FaceSignals:
    landmarks = np.stack(frames)
    if blendshapes is None:
        blendshapes = np.full((len(frames), N_BLENDSHAPES), 0.1)
        for i, frame in enumerate(frames):
            if np.isnan(frame).all():
                blendshapes[i] = np.nan
    return face.FaceSignals(landmarks, blendshapes, BLENDSHAPE_NAMES, fps=15.0)


def test_summarise_matches_hand_computed_statistics():
    frames = np.array([[1.0], [2.0], [4.0]])
    out = summarise(frames, ["x"])
    assert out["x__mean"] == pytest.approx(7 / 3)
    assert out["x__min"] == 1.0
    assert out["x__max"] == 4.0
    assert out["x__mean_abs_delta"] == pytest.approx(1.5)
    assert out["x__std"] == pytest.approx(np.std([1.0, 2.0, 4.0]))


def test_summarise_ignores_missing_frames():
    out = summarise(np.array([[1.0], [np.nan], [3.0]]), ["x"])
    assert out["x__mean"] == pytest.approx(2.0)
    assert out["x__mean_abs_delta"] == pytest.approx(2.0)


def test_channel_with_no_observation_is_zero_not_nan():
    out = summarise(np.full((5, 2), np.nan), ["a", "b"])
    assert set(out) == set(feature_names(["a", "b"]))
    assert all(v == 0.0 for v in out.values())


def test_summarise_rejects_a_channel_count_mismatch():
    with pytest.raises(ValueError, match="expected a"):
        summarise(np.zeros((3, 2)), ["only_one"])


def test_empty_vector_has_the_expected_length():
    assert len(empty_vector(["a", "b"])) == 2 * len(FUNCTIONALS)


def test_normalisation_removes_position_and_scale():
    points = synthetic_landmarks()
    normalised = face.normalise_landmarks(points)
    inter_ocular = np.linalg.norm(
        normalised[face.RIGHT_EYE_OUTER, :2] - normalised[face.LEFT_EYE_OUTER, :2]
    )
    assert inter_ocular == pytest.approx(1.0)

    shifted = points.copy()
    shifted[:, :2] = shifted[:, :2] * 2.5 + np.array([0.3, -0.1])
    np.testing.assert_allclose(
        face.normalise_landmarks(shifted)[:, :2], normalised[:, :2], atol=1e-9
    )


def test_mouth_opening_descriptor_tracks_the_mouth():
    closed = face.geometric_descriptors(
        face.normalise_landmarks(synthetic_landmarks(mouth_open=0.005))
    )
    open_ = face.geometric_descriptors(
        face.normalise_landmarks(synthetic_landmarks(mouth_open=0.05))
    )
    index = face.GEOMETRIC_CHANNELS.index("mouth_opening")
    assert open_[index] > closed[index]


def test_face_features_have_a_fixed_length_and_no_nan():
    detected = signals([synthetic_landmarks(0), synthetic_landmarks(1)])
    undetected = signals([np.full((N_LANDMARKS, 3), np.nan)] * 2)

    with_face = face.extract(detected)
    without_face = face.extract(undetected)

    assert set(with_face) == set(without_face)
    assert not np.isnan(list(with_face.values())).any()
    assert not np.isnan(list(without_face.values())).any()
    assert with_face["face_detection_rate"] == 1.0
    assert without_face["face_detection_rate"] == 0.0


def test_a_clip_with_one_missing_frame_still_yields_features():
    mixed = signals([synthetic_landmarks(0), np.full((N_LANDMARKS, 3), np.nan)])
    features = face.extract(mixed)
    assert features["face_detection_rate"] == 0.5
    assert not np.isnan(list(features.values())).any()


def test_eye_features_include_blink_and_gaze_measures():
    features = eyes.extract(signals([synthetic_landmarks(i) for i in range(10)]))
    for key in ("eye_blink_count", "eye_blink_rate_per_min", "eye_gaze_dispersion"):
        assert key in features
    assert not np.isnan(list(features.values())).any()


def test_blink_counting_counts_runs_of_closed_frames():
    ear = np.array([0.3, 0.3, 0.05, 0.05, 0.3, 0.05, 0.3])
    assert eyes.count_blinks(ear) == 2
    assert eyes.count_blinks(np.array([0.05, 0.05, 0.3])) == 1
    assert eyes.count_blinks(np.array([0.3, 0.3])) == 0
