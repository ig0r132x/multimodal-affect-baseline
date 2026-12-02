"""Extract features once per clip and cache them as Parquet.

Extraction is the only slow step. Once ``features/<dataset>_<modality>.parquet``
exists, every experiment runs in seconds, which is what makes it practical to
re-run the whole study after any change.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from mab.features import MODALITIES, eyes, face, voice

METADATA_COLUMNS = ("clip_id", "actor", "emotion", "dataset")


def extract_clip(
    path: str | Path,
    modalities: Iterable[str] = MODALITIES,
    *,
    model_path: str | Path = face.DEFAULT_MODEL_PATH,
    max_fps: float = 15.0,
) -> dict[str, dict[str, float]]:
    """Extract the requested modalities for one clip.

    The MediaPipe pass is shared: asking for both ``face`` and ``eyes`` decodes
    the video once.
    """
    modalities = tuple(modalities)
    unknown = set(modalities) - set(MODALITIES)
    if unknown:
        raise ValueError(f"unknown modalities: {sorted(unknown)}")

    out: dict[str, dict[str, float]] = {}
    if {"face", "eyes"} & set(modalities):
        signals = face.extract_signals(path, model_path=model_path, max_fps=max_fps)
        if "face" in modalities:
            out["face"] = face.extract(signals)
        if "eyes" in modalities:
            out["eyes"] = eyes.extract(signals)
    if "voice" in modalities:
        out["voice"] = voice.extract(path)
    return out


def build(
    index: pd.DataFrame,
    out_dir: str | Path,
    modalities: Iterable[str] = MODALITIES,
    *,
    model_path: str | Path = face.DEFAULT_MODEL_PATH,
    max_fps: float = 15.0,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Extract features for every clip in ``index`` and write one Parquet per modality.

    Clips that fail extraction are skipped and reported in the returned log rather
    than aborting the run; a missing face is a normal event in real video.

    Returns:
        Mapping ``modality -> parquet path``.
    """
    modalities = tuple(modalities)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = {m: out_dir / f"{index['dataset'].iloc[0]}_{m}.parquet" for m in modalities}
    pending = [m for m, p in targets.items() if overwrite or not p.exists()]
    if not pending:
        return targets

    rows: dict[str, list[dict[str, float]]] = {m: [] for m in pending}
    failures: list[tuple[str, str]] = []
    for clip in index.itertuples():
        try:
            extracted = extract_clip(clip.path, pending, model_path=model_path, max_fps=max_fps)
        except Exception as exc:
            failures.append((clip.clip_id, str(exc)))
            continue
        meta = {c: getattr(clip, c) for c in METADATA_COLUMNS if hasattr(clip, c)}
        for modality, features in extracted.items():
            rows[modality].append(meta | features)

    for modality in pending:
        frame = pd.DataFrame(rows[modality])
        frame.to_parquet(targets[modality], index=False)

    if failures:
        log = out_dir / "extraction_failures.csv"
        pd.DataFrame(failures, columns=["clip_id", "error"]).to_csv(log, index=False)
    return targets


def load(
    features_dir: str | Path, dataset: str, modalities: Iterable[str]
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Load cached features and join the requested modalities on ``clip_id``.

    Returns:
        ``(table, columns_by_modality)``, where ``table`` carries the metadata
        columns plus every feature column.
    """
    features_dir = Path(features_dir)
    merged: pd.DataFrame | None = None
    columns: dict[str, list[str]] = {}

    for modality in modalities:
        path = features_dir / f"{dataset}_{modality}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"missing feature cache {path}; run `make features`")
        frame = pd.read_parquet(path)
        columns[modality] = [c for c in frame.columns if c not in METADATA_COLUMNS]
        if merged is None:
            merged = frame
        else:
            merged = merged.merge(
                frame.drop(columns=["actor", "emotion", "dataset"], errors="ignore"),
                on="clip_id",
                how="inner",
            )

    if merged is None:
        raise ValueError("no modalities requested")
    return merged.reset_index(drop=True), columns
