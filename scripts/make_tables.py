#!/usr/bin/env python3
"""Rebuild the Markdown result tables from the logged runs."""

from __future__ import annotations

import argparse
from pathlib import Path

from mab.tables import build_tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/tables"))
    args = parser.parse_args()

    for path in build_tables(args.runs_dir, args.out_dir):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
