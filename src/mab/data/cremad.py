"""CREMA-D indexing and crowd-sourced human ratings.

Filenames look like ``1001_DFA_ANG_XX.mp4``: actor, sentence code, emotion,
intensity level. Actor age, sex, race and ethnicity live in
``VideoDemographics.csv``; the per-clip rating summary lives in
``processedResults/summaryTable.csv``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from mab.data.labels import CREMAD_EMOTIONS, CREMAD_INTENSITIES

MEDIA_SUFFIXES = (".mp4", ".flv", ".wav")

#: Column in summaryTable.csv holding the majority vote of each rating condition.
HUMAN_VOTE_COLUMNS = {
    "voice": "VoiceVote",
    "face": "FaceVote",
    "multimodal": "MultiModalVote",
}

#: Single-letter vote codes used by the CREMA-D rating files.
VOTE_CODES = {
    "A": "angry",
    "D": "disgust",
    "F": "fearful",
    "H": "happy",
    "N": "neutral",
    "S": "sad",
}


@dataclass(frozen=True, slots=True)
class CremadClip:
    """One CREMA-D recording with its decoded metadata."""

    clip_id: str
    path: Path
    dataset: str
    sentence: str
    emotion: str
    intensity: str
    actor: str


def parse_filename(path: str | Path) -> CremadClip:
    """Decode a CREMA-D filename into a :class:`CremadClip`."""
    path = Path(path)
    fields = path.stem.split("_")
    if len(fields) != 4:
        raise ValueError(f"not a CREMA-D filename: {path.name!r}")

    actor, sentence, emotion, intensity = fields
    if not (actor.isdigit() and len(actor) == 4):
        raise ValueError(f"bad actor id in {path.name!r}")
    if emotion not in CREMAD_EMOTIONS:
        raise ValueError(f"unknown emotion code {emotion!r} in {path.name!r}")
    if intensity not in CREMAD_INTENSITIES:
        raise ValueError(f"unknown intensity code {intensity!r} in {path.name!r}")

    return CremadClip(
        clip_id=path.stem,
        path=path,
        dataset="cremad",
        sentence=sentence,
        emotion=CREMAD_EMOTIONS[emotion],
        intensity=CREMAD_INTENSITIES[intensity],
        actor=f"cremad_{actor}",
    )


def build_index(root: str | Path, *, demographics: str | Path | None = None) -> pd.DataFrame:
    """Index the CREMA-D clips under ``root``, optionally joining actor demographics."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"CREMA-D directory not found: {root} (see data/README.md)")

    rows: list[dict[str, object]] = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in MEDIA_SUFFIXES:
            continue
        try:
            clip = parse_filename(path)
        except ValueError:
            continue
        rows.append(asdict(clip) | {"path": str(path)})

    if not rows:
        raise FileNotFoundError(f"no CREMA-D clips under {root}")
    index = pd.DataFrame(rows).sort_values("clip_id").reset_index(drop=True)

    if demographics is not None:
        index = index.merge(load_demographics(demographics), on="actor", how="left")
    return index


def load_demographics(path: str | Path) -> pd.DataFrame:
    """Load ``VideoDemographics.csv`` with actor ids normalised to ``cremad_<id>``."""
    table = pd.read_csv(path)
    table = table.rename(columns={"ActorID": "actor_id", "Sex": "sex", "Age": "age"})
    table["actor"] = "cremad_" + table["actor_id"].astype(str)
    keep = [c for c in ("actor", "sex", "age", "Race", "Ethnicity") if c in table.columns]
    return table[keep].rename(columns={"Race": "race", "Ethnicity": "ethnicity"})


def load_human_ratings(path: str | Path) -> pd.DataFrame:
    """Load the per-clip human majority votes, one column per rating condition.

    Clips where raters disagreed carry multi-letter votes (for example ``"A:D"``);
    those are returned as ``NA`` so that E5 compares only unambiguous human labels.
    """
    table = pd.read_csv(path)
    if "FileName" not in table.columns:
        raise ValueError(f"{path}: expected a 'FileName' column in the CREMA-D summary table")

    out = pd.DataFrame({"clip_id": table["FileName"].astype(str)})
    for condition, column in HUMAN_VOTE_COLUMNS.items():
        if column not in table.columns:
            continue
        votes = table[column].astype("string").str.strip()
        out[f"human_{condition}"] = votes.where(votes.isin(VOTE_CODES)).map(VOTE_CODES)
    return out
