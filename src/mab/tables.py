"""Generate the Markdown result tables from the logged runs.

The README tables are produced here and never edited by hand, so a number in
the README can always be traced back to a run log with its config, seed and
commit hash.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mab.runlog import latest_runs

PLACEHOLDER = "_No results logged yet. Run `make experiments`._\n"


def build_tables(runs_dir: str | Path, out_dir: str | Path) -> list[Path]:
    """Write one Markdown table per experiment; returns the paths written."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    builders = {
        "e1_unimodal": _unimodal_table,
        "e2_fusion": _fusion_table,
        "e3_cross_dataset": _cross_dataset_table,
        "e5_human_agreement": _human_agreement_table,
    }

    written: list[Path] = []
    for name, builder in builders.items():
        runs = latest_runs(runs_dir, run=name)
        path = out_dir / f"{name}.md"
        path.write_text(PLACEHOLDER if runs.empty else builder(runs))
        written.append(path)
    return written


def _unimodal_table(runs: pd.DataFrame) -> str:
    table = runs.loc[
        :, ["modality", "model", "uar", "uar_ci_low", "uar_ci_high", "macro_f1", "accuracy"]
    ].copy()
    table["UAR (95% CI)"] = table.apply(
        lambda r: f"{r.uar:.3f} [{r.uar_ci_low:.3f}, {r.uar_ci_high:.3f}]", axis=1
    )
    table = table[["modality", "model", "UAR (95% CI)", "macro_f1", "accuracy"]]
    return _markdown("E1 — single modality, actor-independent folds on RAVDESS", table)


def _fusion_table(runs: pd.DataFrame) -> str:
    table = runs.loc[:, ["modality", "fusion", "fusion_strategy", "model", "uar", "macro_f1"]]
    return _markdown("E2 — fusion and ablation", table.sort_values("uar", ascending=False))


def _cross_dataset_table(runs: pd.DataFrame) -> str:
    table = runs.loc[
        :, ["modality", "fusion", "model", "train_dataset", "test_dataset", "uar", "macro_f1"]
    ]
    return _markdown("E3 — cross-dataset generalisation (six shared emotions)", table)


def _human_agreement_table(runs: pd.DataFrame) -> str:
    table = runs.loc[
        :,
        [
            "condition",
            "modalities",
            "n_rated_clips",
            "kappa_model_vs_human",
            "kappa_human_vs_intended",
            "kappa_model_vs_intended",
        ],
    ]
    return _markdown("E5 — agreement with CREMA-D human raters (Cohen's kappa)", table)


def _markdown(title: str, table: pd.DataFrame) -> str:
    rounded = table.round(3)
    return f"### {title}\n\n{rounded.to_markdown(index=False)}\n"
