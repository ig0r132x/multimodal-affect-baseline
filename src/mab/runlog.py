"""Run logging.

Every experiment writes one CSV under ``results/runs/`` holding its metrics
together with the configuration, the seed and the git commit that produced
them. The tables in the README are generated from those CSVs by
``scripts/make_tables.py`` and are never typed by hand.
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

RUNS_DIR = Path("results/runs")


def git_commit() -> str:
    """Short hash of the current commit, suffixed with ``-dirty`` if uncommitted."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return f"{commit}-dirty" if dirty else commit


def write_run(
    name: str,
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    seed: int,
    runs_dir: str | Path = RUNS_DIR,
) -> Path:
    """Write one run's result rows, stamped with config, seed and commit."""
    if not rows:
        raise ValueError(f"run {name!r} produced no rows")

    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    frame = pd.DataFrame(rows)
    frame.insert(0, "run", name)
    frame["seed"] = seed
    frame["commit"] = git_commit()
    frame["timestamp"] = stamp
    frame["config"] = json.dumps(config, sort_keys=True, default=str)

    path = runs_dir / f"{stamp}_{name}.csv"
    frame.to_csv(path, index=False)
    return path


def load_runs(runs_dir: str | Path = RUNS_DIR, run: str | None = None) -> pd.DataFrame:
    """Load every logged run, optionally filtered by name; empty table if none."""
    runs_dir = Path(runs_dir)
    files = sorted(runs_dir.glob("*.csv")) if runs_dir.is_dir() else []
    if not files:
        return pd.DataFrame()

    frame = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return frame[frame["run"] == run].reset_index(drop=True) if run else frame


def latest_runs(runs_dir: str | Path = RUNS_DIR, run: str | None = None) -> pd.DataFrame:
    """Keep only the most recent execution of each run name."""
    frame = load_runs(runs_dir, run)
    if frame.empty:
        return frame
    newest = frame.groupby("run")["timestamp"].transform("max")
    return frame[frame["timestamp"] == newest].reset_index(drop=True)
