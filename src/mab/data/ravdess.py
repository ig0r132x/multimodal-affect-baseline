"""RAVDESS indexing.

Filenames encode everything we need, as seven dash-separated fields:
``modality-vocalChannel-emotion-intensity-statement-repetition-actor``, for
example ``02-01-06-01-02-01-12.mp4``. Actor parity gives the sex: odd actor
numbers are male, even are female.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from mab.data.labels import RAVDESS_EMOTIONS, RAVDESS_INTENSITIES, RAVDESS_STATEMENTS

MODALITIES = {"01": "full_av", "02": "video_only", "03": "audio_only"}
VOCAL_CHANNELS = {"01": "speech", "02": "song"}
VIDEO_SUFFIXES = (".mp4",)
AUDIO_SUFFIXES = (".wav",)


@dataclass(frozen=True, slots=True)
class RavdessClip:
    """One RAVDESS recording with its decoded metadata."""

    clip_id: str
    path: Path
    dataset: str
    modality: str
    vocal_channel: str
    emotion: str
    intensity: str
    statement: str
    repetition: int
    actor: str
    sex: str


def parse_filename(path: str | Path) -> RavdessClip:
    """Decode a RAVDESS filename into a :class:`RavdessClip`.

    Raises:
        ValueError: if the stem does not have seven numeric dash-separated fields
            or any field is outside the documented vocabulary.
    """
    path = Path(path)
    fields = path.stem.split("-")
    if len(fields) != 7 or not all(f.isdigit() and len(f) == 2 for f in fields):
        raise ValueError(f"not a RAVDESS filename: {path.name!r}")

    modality, channel, emotion, intensity, statement, repetition, actor = fields
    for value, vocabulary, what in (
        (modality, MODALITIES, "modality"),
        (channel, VOCAL_CHANNELS, "vocal channel"),
        (emotion, RAVDESS_EMOTIONS, "emotion"),
        (intensity, RAVDESS_INTENSITIES, "intensity"),
        (statement, RAVDESS_STATEMENTS, "statement"),
    ):
        if value not in vocabulary:
            raise ValueError(f"unknown {what} code {value!r} in {path.name!r}")

    actor_number = int(actor)
    if not 1 <= actor_number <= 24:
        raise ValueError(f"actor out of range in {path.name!r}")

    # "Neutral" is only recorded at normal intensity in RAVDESS.
    if emotion == "01" and intensity == "02":
        raise ValueError(f"neutral at strong intensity does not exist: {path.name!r}")

    return RavdessClip(
        clip_id=path.stem,
        path=path,
        dataset="ravdess",
        modality=MODALITIES[modality],
        vocal_channel=VOCAL_CHANNELS[channel],
        emotion=RAVDESS_EMOTIONS[emotion],
        intensity=RAVDESS_INTENSITIES[intensity],
        statement=RAVDESS_STATEMENTS[statement],
        repetition=int(repetition),
        actor=f"ravdess_{actor}",
        sex="male" if actor_number % 2 else "female",
    )


def build_index(
    root: str | Path,
    *,
    vocal_channel: str = "speech",
    modality: str = "full_av",
) -> pd.DataFrame:
    """Index the RAVDESS clips under ``root`` into a metadata table.

    Args:
        root: directory holding the ``Actor_01`` ... ``Actor_24`` folders.
        vocal_channel: keep only ``speech`` or ``song`` (the baseline uses speech).
        modality: keep only this modality; ``full_av`` is the audio-visual set.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"RAVDESS directory not found: {root} (see data/README.md)")

    rows: list[dict[str, object]] = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in VIDEO_SUFFIXES + AUDIO_SUFFIXES:
            continue
        try:
            clip = parse_filename(path)
        except ValueError:
            continue
        if clip.vocal_channel != vocal_channel or clip.modality != modality:
            continue
        rows.append(asdict(clip) | {"path": str(path)})

    if not rows:
        raise FileNotFoundError(f"no RAVDESS {modality}/{vocal_channel} clips under {root}")
    return pd.DataFrame(rows).sort_values("clip_id").reset_index(drop=True)
