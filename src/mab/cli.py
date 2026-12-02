"""Command line entry point: ``mab <command>`` (or ``python -m mab <command>``)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from mab.config import Config, load_config

app = typer.Typer(
    add_completion=False,
    help="Multimodal affect baseline: face, eyes and voice, speaker-independent, CPU only.",
)

ConfigOption = Annotated[Path, typer.Option("--config", "-c", help="Path to a YAML config.")]


@app.command()
def splits(
    config: ConfigOption = Path("configs/ravdess.yaml"),
    out: Annotated[Path | None, typer.Option(help="Where to write the fold table.")] = None,
) -> None:
    """Build the actor-independent RAVDESS folds and write them to CSV."""
    from mab.data.splits import make_ravdess_folds, write_folds

    cfg = load_config(config)
    folds = make_ravdess_folds(
        n_folds=cfg.get("splits.n_folds", 6), seed=cfg.get("splits.seed", 20270110)
    )
    path = write_folds(folds, out or cfg.get("paths.folds", "splits/ravdess_folds.csv"))

    counts = folds.groupby(["fold", "sex"]).size().unstack(fill_value=0)
    typer.echo(f"wrote {path} ({folds['actor'].nunique()} actors, {folds['fold'].nunique()} folds)")
    typer.echo(counts.to_string())


@app.command()
def index(config: ConfigOption) -> None:
    """Index a dataset's clips and print a short summary of what was found."""
    table = _build_index(load_config(config))
    typer.echo(f"{len(table)} clips, {table['actor'].nunique()} actors")
    typer.echo(table["emotion"].value_counts().to_string())


@app.command()
def features(
    config: ConfigOption,
    overwrite: Annotated[bool, typer.Option(help="Re-extract even if a cache exists.")] = False,
) -> None:
    """Extract and cache face, eye and voice features for a dataset."""
    from mab.features.cache import build

    cfg = load_config(config)
    table = _build_index(cfg)
    written = build(
        table,
        cfg.get("paths.features", "data/features"),
        cfg.get("modalities", ["face", "eyes", "voice"]),
        model_path=cfg.get("paths.face_model", "models/face_landmarker.task"),
        max_fps=cfg.get("extraction.max_fps", 15.0),
        overwrite=overwrite,
    )
    for modality, path in written.items():
        typer.echo(f"{modality}: {path}")


@app.command()
def run(config: ConfigOption) -> None:
    """Run one experiment (E1 to E6) described by a config file."""
    from mab import pipelines

    cfg = load_config(config)
    experiment = cfg.require("experiment")
    path = pipelines.dispatch(experiment, cfg)
    typer.echo(f"{experiment}: wrote {path}")


@app.command()
def tables(
    runs_dir: Annotated[Path, typer.Option(help="Directory of logged runs.")] = Path(
        "results/runs"
    ),
    out_dir: Annotated[Path, typer.Option(help="Where to write the Markdown tables.")] = Path(
        "results/tables"
    ),
) -> None:
    """Rebuild the Markdown tables used in the README from the logged runs."""
    from mab.tables import build_tables

    written = build_tables(runs_dir, out_dir)
    for path in written:
        typer.echo(f"wrote {path}")


def _build_index(cfg: Config):  # noqa: ANN202
    dataset = cfg.require("dataset")
    if dataset == "ravdess":
        from mab.data.ravdess import build_index

        return build_index(
            cfg.require("paths.root"),
            vocal_channel=cfg.get("vocal_channel", "speech"),
            modality=cfg.get("av_modality", "full_av"),
        )
    if dataset == "cremad":
        from mab.data.cremad import build_index

        return build_index(cfg.require("paths.root"), demographics=cfg.get("paths.demographics"))
    raise typer.BadParameter(f"unknown dataset {dataset!r}")


if __name__ == "__main__":  # pragma: no cover
    app()
