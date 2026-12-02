#!/usr/bin/env python3
"""Fetch the datasets and the MediaPipe model bundle into ``data/``.

RAVDESS and the MediaPipe bundle download automatically. CREMA-D is served from
a GitHub repository that uses Git LFS and asks users to accept its terms, so it
is cloned rather than unzipped from a direct link; see ``data/README.md``.

Nothing downloaded here is committed: ``data/`` is in ``.gitignore`` and both
datasets keep their own licences.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

RAVDESS_AV_SPEECH = "https://zenodo.org/records/1188976/files/Video_Speech_Actor_{actor:02d}.zip"
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
CREMAD_REPO = "https://github.com/CheyneyComputerScience/CREMA-D.git"


def download(url: str, destination: Path) -> Path:
    """Download ``url`` to ``destination`` unless it is already there."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        print(f"already present: {destination}")
        return destination

    print(f"downloading {url}")
    temporary = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url) as response, temporary.open("wb") as out:
        shutil.copyfileobj(response, out)
    temporary.rename(destination)
    return destination


def fetch_ravdess(root: Path, actors: range) -> None:
    """Download and unpack the audio-visual speech archives, one per actor."""
    root.mkdir(parents=True, exist_ok=True)
    for actor in actors:
        if (root / f"Actor_{actor:02d}").is_dir():
            continue
        archive = download(RAVDESS_AV_SPEECH.format(actor=actor), root / f"actor_{actor:02d}.zip")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(root)
        archive.unlink()
    print(f"RAVDESS ready in {root}")


def fetch_cremad(root: Path) -> None:
    """Clone CREMA-D, which is distributed through Git LFS."""
    if root.is_dir() and any(root.iterdir()):
        print(f"already present: {root}")
        return
    if shutil.which("git-lfs") is None:
        sys.exit("git-lfs is required for CREMA-D: install it, then re-run this script")

    root.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", CREMAD_REPO, str(root)], check=True)
    subprocess.run(["git", "lfs", "pull"], cwd=root, check=True)
    print(f"CREMA-D ready in {root}")


def fetch_models(path: Path) -> None:
    """Download the MediaPipe Face Landmarker bundle."""
    download(FACE_LANDMARKER_URL, path)
    print(f"face landmarker ready at {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("ravdess", "cremad", "models", "all"), default="all")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-path", type=Path, default=Path("models/face_landmarker.task"))
    parser.add_argument("--actors", type=int, nargs=2, metavar=("FIRST", "LAST"), default=(1, 24))
    args = parser.parse_args()

    if args.dataset in ("models", "all"):
        fetch_models(args.model_path)
    if args.dataset in ("ravdess", "all"):
        fetch_ravdess(args.data_dir / "ravdess", range(args.actors[0], args.actors[1] + 1))
    if args.dataset in ("cremad", "all"):
        fetch_cremad(args.data_dir / "cremad")


if __name__ == "__main__":
    main()
