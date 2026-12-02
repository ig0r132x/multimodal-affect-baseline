"""Actor-independent cross-validation folds.

Every split in this project is by person. The same actor never appears in both
training and test data, otherwise a model can identify the actor instead of the
emotion and the reported scores are inflated.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAVDESS_ACTORS = tuple(f"ravdess_{i:02d}" for i in range(1, 25))


def actor_sex(actor: str) -> str:
    """RAVDESS actor sex: odd numbers are male, even are female."""
    return "male" if int(actor.rsplit("_", 1)[1]) % 2 else "female"


def make_ravdess_folds(n_folds: int = 6, seed: int = 20270110) -> pd.DataFrame:
    """Assign the 24 RAVDESS actors to ``n_folds`` sex-balanced folds.

    With the default of 6 folds each fold holds 4 actors, 2 female and 2 male.

    Returns:
        A table with one row per actor and the columns ``actor``, ``sex`` and ``fold``.
    """
    if 24 % n_folds:
        raise ValueError(f"24 actors do not divide evenly into {n_folds} folds")
    per_fold = 24 // n_folds
    if per_fold % 2:
        raise ValueError(f"{per_fold} actors per fold cannot be sex-balanced")

    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for sex in ("female", "male"):
        actors = np.array([a for a in RAVDESS_ACTORS if actor_sex(a) == sex])
        rng.shuffle(actors)
        for fold, chunk in enumerate(np.array_split(actors, n_folds)):
            rows.extend({"actor": a, "sex": sex, "fold": fold} for a in chunk)

    return pd.DataFrame(rows).sort_values(["fold", "actor"]).reset_index(drop=True)


def write_folds(folds: pd.DataFrame, path: str | Path) -> Path:
    """Write a fold table to CSV, creating parent directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(path, index=False)
    return path


def load_folds(path: str | Path) -> pd.DataFrame:
    """Load a versioned fold table."""
    folds = pd.read_csv(path)
    missing = {"actor", "fold"} - set(folds.columns)
    if missing:
        raise ValueError(f"{path}: fold table is missing columns {sorted(missing)}")
    return folds


def iter_folds(
    metadata: pd.DataFrame, folds: pd.DataFrame
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Yield ``(fold, train_positions, test_positions)`` for each actor-held-out fold.

    Args:
        metadata: clip table with an ``actor`` column, aligned row-for-row with the
            feature matrix the caller will index.
        folds: output of :func:`make_ravdess_folds` or :func:`load_folds`.
    """
    unknown = set(metadata["actor"]) - set(folds["actor"])
    if unknown:
        raise ValueError(f"actors missing from the fold table: {sorted(unknown)}")

    fold_of = dict(zip(folds["actor"], folds["fold"], strict=True))
    assigned = metadata["actor"].map(fold_of).to_numpy()
    positions = np.arange(len(metadata))
    return [
        (int(fold), positions[assigned != fold], positions[assigned == fold])
        for fold in sorted(folds["fold"].unique())
    ]
