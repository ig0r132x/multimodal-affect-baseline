"""Facial features from MediaPipe Face Landmarker.

One MediaPipe pass per clip produces both the face and the eye features: the
landmarks and blendshapes are extracted once (:func:`extract_signals`) and then
read by this module and by :mod:`mab.features.eyes`.

Raw landmark coordinates are not used as features directly. 478 points times
three axes times seven functionals would give roughly ten thousand columns for
1,440 clips, so v0.1 keeps the 52 blendshapes plus a small set of interpretable
geometric descriptors. Landmark-level features are listed as v0.2 work.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from mab.features.aggregate import empty_vector, summarise

# MediaPipe canonical face mesh indices used by the geometric descriptors.
LEFT_EYE_OUTER, LEFT_EYE_INNER = 33, 133
RIGHT_EYE_INNER, RIGHT_EYE_OUTER = 362, 263
LEFT_EYE_TOP, LEFT_EYE_BOTTOM = 159, 145
RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM = 386, 374
LEFT_IRIS = (468, 469, 470, 471, 472)
RIGHT_IRIS = (473, 474, 475, 476, 477)
MOUTH_LEFT, MOUTH_RIGHT = 61, 291
LIP_TOP, LIP_BOTTOM = 13, 14
LEFT_BROW, RIGHT_BROW = 105, 334
LEFT_BROW_INNER, RIGHT_BROW_INNER = 55, 285
NOSE_TIP, NOSE_BRIDGE, CHIN, FOREHEAD = 1, 168, 152, 10

GEOMETRIC_CHANNELS: tuple[str, ...] = (
    "mouth_width",
    "mouth_opening",
    "mouth_aspect_ratio",
    "lip_corner_raise",
    "brow_raise_left",
    "brow_raise_right",
    "brow_inner_distance",
    "jaw_drop",
    "nose_to_mouth",
    "head_roll",
    "head_yaw_proxy",
    "head_pitch_proxy",
)

#: Default location of the Face Landmarker model bundle.
DEFAULT_MODEL_PATH = Path("models/face_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


@dataclass(frozen=True, slots=True)
class FaceSignals:
    """Per-frame MediaPipe output for one clip.

    Attributes:
        landmarks: ``(n_frames, 478, 3)``; frames with no detected face are ``NaN``.
        blendshapes: ``(n_frames, 52)``; frames with no detected face are ``NaN``.
        blendshape_names: the 52 blendshape names, in column order.
        fps: frame rate the clip was sampled at, needed for blink rate.
    """

    landmarks: np.ndarray
    blendshapes: np.ndarray
    blendshape_names: tuple[str, ...]
    fps: float

    @property
    def n_frames(self) -> int:
        return int(self.landmarks.shape[0])

    @property
    def n_detected(self) -> int:
        return int((~np.isnan(self.landmarks[:, 0, 0])).sum())

    @property
    def detection_rate(self) -> float:
        return self.n_detected / self.n_frames if self.n_frames else 0.0


def extract_signals(
    video_path: str | Path,
    *,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    max_fps: float = 15.0,
) -> FaceSignals:
    """Run MediaPipe Face Landmarker over a clip.

    Frames are subsampled to at most ``max_fps``, which is enough for 3-4 second
    clips and keeps CPU-only extraction tractable.

    Raises:
        ImportError: if the ``features`` extra is not installed.
        FileNotFoundError: if the clip or the model bundle is missing.
    """
    cv2 = _import_cv2()
    landmarker = _load_landmarker(str(model_path))

    video_path = Path(video_path)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")

    source_fps = capture.get(cv2.CAP_PROP_FPS) or max_fps
    stride = max(1, round(source_fps / max_fps))
    sampled_fps = source_fps / stride

    landmark_frames: list[np.ndarray] = []
    blendshape_frames: list[np.ndarray] = []
    names: tuple[str, ...] = ()
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % stride:
            index += 1
            continue
        index += 1
        landmarks, blendshapes, names = _detect(landmarker, frame, names)
        landmark_frames.append(landmarks)
        blendshape_frames.append(blendshapes)
    capture.release()

    if not landmark_frames:
        raise ValueError(f"no frames decoded from {video_path}")

    return FaceSignals(
        landmarks=np.stack(landmark_frames),
        blendshapes=np.stack(blendshape_frames),
        blendshape_names=names,
        fps=sampled_fps,
    )


def normalise_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Centre on the eye midpoint, scale by inter-ocular distance, de-rotate roll.

    This removes the effect of where the actor sits in the frame and how large
    the face is, so the descriptors describe expression rather than framing.
    """
    points = np.array(landmarks, dtype=float)
    left, right = points[LEFT_EYE_OUTER, :2], points[RIGHT_EYE_OUTER, :2]
    centre = (left + right) / 2.0
    offset = right - left
    scale = float(np.hypot(*offset))
    if not np.isfinite(scale) or scale < 1e-6:
        return np.full_like(points, np.nan)

    angle = float(np.arctan2(offset[1], offset[0]))
    cos, sin = np.cos(-angle), np.sin(-angle)
    rotation = np.array([[cos, -sin], [sin, cos]])

    points[:, :2] = (points[:, :2] - centre) @ rotation.T / scale
    points[:, 2] = points[:, 2] / scale
    return points


def geometric_descriptors(landmarks: np.ndarray) -> np.ndarray:
    """Interpretable expression descriptors from one normalised landmark frame."""
    if np.isnan(landmarks).all():
        return np.full(len(GEOMETRIC_CHANNELS), np.nan)

    p = landmarks
    mouth_width = float(np.linalg.norm(p[MOUTH_RIGHT, :2] - p[MOUTH_LEFT, :2]))
    mouth_opening = float(abs(p[LIP_BOTTOM, 1] - p[LIP_TOP, 1]))
    mouth_centre_y = (p[MOUTH_LEFT, 1] + p[MOUTH_RIGHT, 1]) / 2.0
    lip_mid_y = (p[LIP_TOP, 1] + p[LIP_BOTTOM, 1]) / 2.0
    eye_line_y = (p[LEFT_EYE_OUTER, 1] + p[RIGHT_EYE_OUTER, 1]) / 2.0

    return np.array(
        [
            mouth_width,
            mouth_opening,
            mouth_opening / mouth_width if mouth_width > 1e-6 else np.nan,
            lip_mid_y - mouth_centre_y,
            float(p[LEFT_EYE_TOP, 1] - p[LEFT_BROW, 1]),
            float(p[RIGHT_EYE_TOP, 1] - p[RIGHT_BROW, 1]),
            float(np.linalg.norm(p[RIGHT_BROW_INNER, :2] - p[LEFT_BROW_INNER, :2])),
            float(abs(p[CHIN, 1] - p[NOSE_TIP, 1])),
            float(abs(p[NOSE_TIP, 1] - lip_mid_y)),
            float(p[FOREHEAD, 0] - p[CHIN, 0]),
            float(p[NOSE_TIP, 0]),
            float(p[NOSE_TIP, 1] - eye_line_y),
        ]
    )


def frame_matrix(signals: FaceSignals) -> tuple[np.ndarray, list[str]]:
    """Build the ``(n_frames, n_channels)`` face matrix: blendshapes plus geometry."""
    geometry = np.stack(
        [geometric_descriptors(normalise_landmarks(frame)) for frame in signals.landmarks]
    )
    matrix = np.hstack([signals.blendshapes, geometry])
    names = [f"face_bs_{n}" for n in signals.blendshape_names]
    names += [f"face_geo_{n}" for n in GEOMETRIC_CHANNELS]
    return matrix, names


def extract(signals: FaceSignals) -> dict[str, float]:
    """Face feature vector for one clip, including the face detection rate."""
    matrix, names = frame_matrix(signals)
    features = summarise(matrix, names) if signals.n_detected else empty_vector(names)
    features["face_detection_rate"] = signals.detection_rate
    return features


def _detect(
    landmarker: Any,
    frame: np.ndarray,
    names: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Run the landmarker on one BGR frame, returning NaNs when no face is found."""
    import mediapipe as mp

    rgb = frame[:, :, ::-1].copy()
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(image)

    n_blendshapes = len(names) if names else 52
    if not result.face_landmarks:
        return (
            np.full((478, 3), np.nan),
            np.full(n_blendshapes, np.nan),
            names,
        )

    landmarks = np.array([[p.x, p.y, p.z] for p in result.face_landmarks[0]], dtype=float)
    categories = result.face_blendshapes[0] if result.face_blendshapes else []
    blendshapes = np.array([c.score for c in categories], dtype=float)
    if not names and categories:
        names = tuple(c.category_name for c in categories)
    return landmarks, blendshapes, names


@lru_cache(maxsize=2)
def _load_landmarker(model_path: str):  # noqa: ANN202
    """Create a Face Landmarker in image mode (cached: loading the bundle is slow)."""
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"MediaPipe model bundle not found at {model_path}. "
            f"Run `python scripts/download_data.py --dataset models` or fetch {MODEL_URL}"
        )
    try:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "mediapipe is required for face features: `uv sync --extra features`"
        ) from exc

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=False,
        num_faces=1,
    )
    return vision.FaceLandmarker.create_from_options(options)


def _import_cv2():  # noqa: ANN202
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError("opencv is required to read video: `uv sync --extra features`") from exc
    return cv2
